import { act, render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, expect, it, vi } from "vitest";
import { EvalCost } from "./cost";
import { PublicAPIProvider } from "../../api/context";
import type { EvalExperiment } from "../../api/evals";
import { testAPI } from "../../test/render";
import { json } from "../../test/responses";

afterEach(() => vi.useRealTimers());

function fixture(initial: EvalExperiment["state"] = "running") {
  vi.useFakeTimers();
  const reads: string[] = [];
  let pending = true;
  let failing = false;
  const { api } = testAPI((request) => {
    reads.push(new URL(request.url).pathname);
    if (failing)
      return json(
        {
          error: {
            code: "storage_transaction_conflict",
            message: "Retry",
            retryable: true,
          },
        },
        503,
      );
    return json({
      total: {
        amount: pending ? "1" : "2",
        executions: 1,
        priced: 1,
        basis: "reported",
        coverage: pending ? "pending" : "complete",
        pending,
      },
      variants: {},
    });
  });
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, refetchOnWindowFocus: false } },
  });
  const tree = (state: EvalExperiment["state"], id = "review") => (
    <QueryClientProvider client={client}>
      <PublicAPIProvider api={api}>
        <EvalCost experiment={{ experimentId: id, state } as EvalExperiment} />
      </PublicAPIProvider>
    </QueryClientProvider>
  );
  const view = render(tree(initial));
  return {
    reads,
    setPending: (value: boolean) => {
      pending = value;
    },
    setFailing: (value: boolean) => {
      failing = value;
    },
    state: (state: EvalExperiment["state"], id?: string) =>
      view.rerender(tree(state, id)),
    close: () => {
      view.unmount();
      client.clear();
    },
  };
}
const advance = async (ms = 1) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
};

it.each(["finished", "cancelled"] as const)(
  "loads the final price on %s and stops settled polling",
  async (state) => {
    const f = fixture();
    try {
      await advance();
      expect(screen.getByTitle("USD 1")).toBeInTheDocument();
      f.setPending(false);
      f.state(state);
      await advance();
      expect(screen.getByTitle("USD 2")).toBeInTheDocument();
      expect(f.reads).toHaveLength(2);
      expect(screen.queryByText("Updating")).not.toBeInTheDocument();
      await advance(120_000);
      expect(f.reads).toHaveLength(2);
    } finally {
      f.close();
    }
  },
);

it("continues pending terminal prices and scopes a changed experiment", async () => {
  const f = fixture();
  try {
    await advance();
    f.state("finished");
    await advance();
    expect(f.reads).toHaveLength(2);
    f.setPending(false);
    await advance(30_000);
    expect(screen.getByTitle("USD 2")).toBeInTheDocument();
    expect(f.reads).toHaveLength(3);
    f.state("finished", "other");
    await advance();
    expect(f.reads.at(-1)).toBe("/v1/eval-experiments/other/llm-cost");
    const count = f.reads.length;
    await advance(120_000);
    expect(f.reads).toHaveLength(count);
  } finally {
    f.close();
  }
});

it("backs off while a terminal price read fails and resumes to settlement", async () => {
  const f = fixture();
  try {
    await advance();
    f.setFailing(true);
    f.state("finished");
    await advance();
    expect(f.reads).toHaveLength(2);
    await advance(30_000);
    expect(f.reads).toHaveLength(2);
    f.setFailing(false);
    f.setPending(false);
    await advance(30_000);
    expect(f.reads).toHaveLength(3);
    expect(screen.getByTitle("USD 2")).toBeInTheDocument();
  } finally {
    f.close();
  }
});
