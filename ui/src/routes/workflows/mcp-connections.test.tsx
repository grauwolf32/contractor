import { act, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { RuntimeLabelBinding } from "../../api/operations";
import { queryKeys } from "../../api/query-keys";
import { RunDraftStoreContext } from "../../run-drafts/context";
import { RunDraftMemoryStore } from "../../run-drafts/memory";
import { workflowResource } from "../../test/builders-execution";
import { fakeServer } from "../../test/fake-server";
import { renderWithAPI } from "../../test/render";
import { json, page } from "../../test/responses";
import { mcpConnectionCoverage } from "./mcp-coverage";
import { WorkflowRunForm } from "./run-form";

const digest = `sha256:${"a".repeat(64)}`;
const otherDigest = `sha256:${"b".repeat(64)}`;
function binding(
  label: string,
  mcp: RuntimeLabelBinding["summary"]["mcp"] = {
    state: "configured",
    valueDigest: digest,
  },
): RuntimeLabelBinding {
  return {
    label,
    config: { name: label, version: "1", digest },
    revision: "1",
    createdBy: "user_local",
    updatedBy: "user_local",
    createdAt: "2026-12-19T00:00:00Z",
    updatedAt: "2026-12-19T00:00:00Z",
    summary: { mcp, otherSections: [] },
  };
}
const requirements = {
  required: true,
  totalConsumers: 1,
  truncated: false,
  consumers: [
    { stage: "execute", logicalAgent: "analyst", tools: ["docs-lookup"] },
  ],
};

describe("MCP connection coverage", () => {
  it.each([
    {
      name: "inherited",
      selected: [],
      defaultValue: { state: "configured", valueDigest: digest },
      state: "configured",
      ready: true,
    },
    {
      name: "missing",
      selected: [],
      defaultValue: { state: "absent" },
      state: "absent",
      ready: false,
    },
    {
      name: "explicit replaces default",
      selected: ["different"],
      defaultValue: { state: "configured", valueDigest: digest },
      state: "configured",
      ready: true,
    },
    {
      name: "equal profiles",
      selected: ["same", "equal"],
      defaultValue: { state: "absent" },
      state: "configured",
      ready: true,
    },
    {
      name: "different profiles",
      selected: ["same", "different"],
      defaultValue: { state: "absent" },
      state: "conflict",
      ready: false,
    },
    {
      name: "clear",
      selected: ["clear"],
      defaultValue: { state: "configured", valueDigest: digest },
      state: "clear",
      ready: false,
    },
    {
      name: "clear versus object",
      selected: ["same", "clear"],
      defaultValue: { state: "absent" },
      state: "conflict",
      ready: false,
    },
    {
      name: "unavailable retained label",
      selected: ["gone"],
      defaultValue: { state: "configured", valueDigest: digest },
      state: "unavailable",
      ready: false,
    },
  ] as const)("reports $name without remote authority", (test) => {
    const result = mcpConnectionCoverage({
      required: true,
      complete: true,
      failed: false,
      selected: test.selected,
      bindings: [
        binding("default", test.defaultValue),
        binding("same"),
        binding("equal"),
        binding("different", { state: "configured", valueDigest: otherDigest }),
        binding("clear", { state: "clear" }),
      ],
    });
    expect(result).toMatchObject({ state: test.state, ready: test.ready });
  });
  it("keeps partial and failed reads distinct from missing configuration", () => {
    const input = {
      required: true,
      selected: [],
      bindings: [binding("default")],
      complete: false,
      failed: false,
    };
    expect(mcpConnectionCoverage(input).state).toBe("loading");
    expect(
      mcpConnectionCoverage({ ...input, complete: true, failed: true }).state,
    ).toBe("unavailable");
    expect(mcpConnectionCoverage({ ...input, required: false }).ready).toBe(
      true,
    );
  });
});

it("loads the 201st choice, preserves other labels and replays an ambiguous Run after rebind", async () => {
  const native = binding("native-settings", { state: "absent" });
  native.summary.otherSections = ["worker.telemetry"];
  const docs = binding("zz-docs");
  docs.summary.otherSections = ["worker.httpProxy"];
  const labels = [
    ...Array.from({ length: 198 }, (_, i) =>
      binding(`a-${String(i).padStart(3, "0")}`, { state: "absent" }),
    ),
    binding("default", { state: "absent" }),
    native,
    docs,
  ];
  const submissions: { key: string | null; body: unknown }[] = [];
  const workflow = workflowResource("mcp-fixture", "1", {
    mcpRequirements: requirements,
  });
  const view = renderWithAPI(
    <RunDraftStoreContext.Provider
      value={new RunDraftMemoryStore("user_local")}
    >
      <WorkflowRunForm workflow={workflow} />
    </RunDraftStoreContext.Provider>,
    {
      server: fakeServer({
        "GET /v1/operations/runtime-labels": ({ url }) => {
          const start = Number(url.searchParams.get("cursor") ?? "0");
          const next = Math.min(start + 50, labels.length);
          return json(
            page(
              labels.slice(start, next),
              next < labels.length ? String(next) : undefined,
            ),
          );
        },
        "POST /v1/runs": async ({ request }) => {
          submissions.push({
            key: request.headers.get("Idempotency-Key"),
            body: await request.json(),
          });
          throw new TypeError("fixture lost reply after commit");
        },
      }),
    },
  );
  await waitFor(() =>
    expect(screen.getByRole("option", { name: "zz-docs" })).toBeInTheDocument(),
  );
  await view.user.click(
    screen.getByText("Runtime configuration", { selector: "strong" }),
  );
  await view.user.click(
    screen.getByRole("checkbox", { name: /native-settings/ }),
  );
  await view.user.selectOptions(
    screen.getByLabelText("Tool connection"),
    "zz-docs",
  );
  expect(
    screen.getByText(/also changes network proxy settings/),
  ).toBeInTheDocument();
  await view.user.click(
    screen.getByRole("button", { name: "Start Workflow Run" }),
  );
  await screen.findByText("The Run may already exist.");
  expect(submissions).toHaveLength(1);
  expect(submissions[0]!.body).toMatchObject({
    workflow: "mcp-fixture@1",
    runtimeLabels: ["native-settings", "zz-docs"],
  });
  expect(Object.keys(submissions[0]!.body as object)).not.toContain("mcp");
  act(() => {
    view.queryClient.setQueryData(queryKeys.operations.runtimeLabels.picker, {
      pages: [
        {
          items: [binding("default", { state: "absent" })],
          page: { hasMore: false },
        },
      ],
      pageParams: [null],
    });
  });
  await view.user.click(
    screen.getByRole("button", { name: "Retry same request" }),
  );
  await waitFor(() => expect(submissions).toHaveLength(2));
  expect(submissions[1]).toEqual(submissions[0]);
  const paths = view.requests.map((request) => new URL(request.url).pathname);
  expect(
    paths.filter((path) => path === "/v1/operations/runtime-labels"),
  ).toHaveLength(5);
  expect(
    paths.some(
      (path) => path.includes("runtime-configs") || path.includes("/mcp"),
    ),
  ).toBe(false);
});
