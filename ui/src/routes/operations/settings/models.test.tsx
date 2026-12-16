import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { conforming } from "../../../test/builders";
import { operationsSnapshot } from "../../../test/builders-execution";
import { renderApplication } from "../../../test/application";
import { json, preconditionFailed } from "../../../test/responses";
import type { Routes } from "../../../test/fake-server";
import type { ModelSelectionValue } from "../../../api/model-selection";

const digest = `sha256:${"b".repeat(64)}`;
const models = ["alpha", "beta"].map((id) => ({
  id,
  digest,
  upstreamModel: `test/${id}`,
  contextWindowTokens: id === "alpha" ? 128000 : 1000000,
  maxOutputTokens: 32768,
  policies: {
    planner: `planner_${id}@1`,
    worker: `worker_${id}@1`,
    summarizer: `summarizer_${id}@1`,
    audit_completion_worker: `audit_${id}@1`,
  },
}));
function response(selection: ModelSelectionValue, revision: string) {
  return json(
    conforming("ModelSelectionInfo", {
      configured: true,
      models,
      selection,
      revision,
      catalogDigest: digest,
      updatedAt: "2026-10-21T00:00:00Z",
    }),
    200,
    { ETag: `"${revision}:${digest.slice(7)}"`, "Cache-Control": "no-store" },
  );
}
const common: Routes = {
  "GET /v1/operations/snapshot": () => json(operationsSnapshot()),
  "GET /v1/settings/git-key": () => json({ configured: false }),
  "GET /v1/operations/settings/scheduler": () =>
    json(
      {
        modelLimits: { alpha: 1, beta: 4 },
        catalogDigest: digest,
        maxConcurrentToolRuns: 2,
        revision: "1",
        updatedAt: "2026-10-21T00:00:00Z",
      },
      200,
      {
        ETag: `"1:${digest.slice(7)}"`,
        "Cache-Control": "no-store",
      },
    ),
};

describe("Server model selection", () => {
  it("saves one default and independent role choices with the current ETag", async () => {
    let saved: ModelSelectionValue = { defaultModel: "alpha", roles: {} };
    let revision = "1";
    const { requests } = renderApplication("/operations/settings", {
      capabilities: ["user", "operations"],
      server: {
        ...common,
        "GET /v1/operations/settings/models": () => response(saved, revision),
        "PUT /v1/operations/settings/models": async ({ request }) => {
          expect(request.headers.get("If-Match")).toBe(
            `"1:${digest.slice(7)}"`,
          );
          saved = (await request.json()) as ModelSelectionValue;
          expect(saved).toEqual({
            defaultModel: "beta",
            roles: { summarizer: "alpha", assistant: "alpha" },
          });
          revision = "2";
          return response(saved, revision);
        },
      },
    });
    const model = await screen.findByRole("radio", {
      name: "Default model beta",
    });
    fireEvent.click(model);
    fireEvent.click(screen.getByText("Models by role"));
    const assistant = screen.getByRole("combobox", { name: "Assistant model" });
    expect(assistant).toHaveDisplayValue("Use Worker model · beta");
    expect(assistant).toHaveAccessibleDescription(/project takes priority/);
    fireEvent.change(assistant, { target: { value: "alpha" } });
    fireEvent.change(
      screen.getByRole("combobox", { name: "Summarizer model" }),
      { target: { value: "alpha" } },
    );
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    fireEvent.click(screen.getByRole("button", { name: "Review changes" }));
    fireEvent.click(
      screen.getByRole("button", { name: "Save model defaults" }),
    );
    expect(
      await screen.findByText("Model defaults saved for new executions."),
    ).toBeInTheDocument();
    expect(model).toBeChecked();
    fireEvent.click(screen.getByText("Models by role"));
    expect(
      screen.getByRole("combobox", { name: "Summarizer model" }),
    ).toHaveValue("alpha");
    expect(
      screen.getByRole("combobox", { name: "Assistant model" }),
    ).toHaveValue("alpha");
    expect(
      screen.queryByRole("button", { name: "Save model defaults" }),
    ).not.toBeInTheDocument();
    expect(
      requests.filter(
        (request) =>
          request.method === "PUT" &&
          new URL(request.url).pathname.endsWith("/models"),
      ),
    ).toHaveLength(1);
  });

  it("keeps the saved choice distinct from preview capacity and discards locally", async () => {
    const { requests } = renderApplication(
      "/operations/settings#model-selection",
      {
        capabilities: ["user", "operations"],
        server: {
          ...common,
          "GET /v1/operations/settings/models": () =>
            response({ defaultModel: "alpha", roles: { worker: "beta" } }, "1"),
        },
      },
    );
    const model = await screen.findByRole("radio", {
      name: "Default model beta",
    });
    expect(
      screen.getByRole("radio", { name: "Default model alpha" }),
    ).toHaveAccessibleDescription(/128,000/);
    fireEvent.click(model);
    expect(model).toHaveAccessibleDescription(/1,000,000/);
    fireEvent.click(screen.getByText("Saved selection and limits"));
    const saved = screen.getByLabelText("Saved model selection");
    expect(saved).toHaveTextContent(/Saved default\s*alpha/);
    expect(saved).toHaveTextContent(/128,000 tokens/);
    expect(saved).toHaveTextContent(/Worker\s*beta/);
    fireEvent.click(screen.getByRole("button", { name: "Discard changes" }));
    expect(
      screen.getByRole("radio", { name: "Default model alpha" }),
    ).toBeChecked();
    expect(
      screen.getByRole("radio", { name: "Default model alpha" }),
    ).toHaveAccessibleDescription(/128,000/);
    expect(screen.queryByText("Unsaved changes")).not.toBeInTheDocument();
    expect(requests.some((r) => r.method === "PUT")).toBe(false);
  });

  it("keeps the user on the current draft when they decline navigation", async () => {
    const { requests } = renderApplication("/operations/settings", {
      capabilities: ["user", "operations"],
      server: {
        ...common,
        "GET /v1/operations/settings/models": () =>
          response({ defaultModel: "alpha", roles: {} }, "1"),
      },
    });
    const input = await screen.findByLabelText("Concurrent steps · beta");
    fireEvent.change(input, { target: { value: "5" } });
    fireEvent.click(screen.getByRole("button", { name: "Edited 1" }));
    fireEvent.click(
      within(
        screen.getByRole("navigation", { name: "Operations sections" }),
      ).getByRole("link", { name: "Runtime Agents" }),
    );
    expect(
      await screen.findByRole("alertdialog", { name: "Leave settings?" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Stay" }));
    expect(input).toHaveValue(5);
    fireEvent.click(
      screen.getByRole("button", { name: "Reset to saved values" }),
    );
    fireEvent.change(input, { target: { value: "6" } });
    expect(screen.getByRole("button", { name: "All 2" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByLabelText("Concurrent steps · alpha")).toHaveValue(1);
    expect(requests.some((r) => r.method === "PUT")).toBe(false);
  });

  it("keeps a group of limits for review after resetting a conflicting model draft", async () => {
    let revision = "1";
    const { requests } = renderApplication("/operations/settings", {
      capabilities: ["user", "operations"],
      server: {
        ...common,
        "GET /v1/operations/settings/models": () =>
          response({ defaultModel: "alpha", roles: {} }, revision),
        "PUT /v1/operations/settings/models": () => {
          revision = "2";
          return preconditionFailed();
        },
      },
    });
    fireEvent.click(
      await screen.findByRole("radio", { name: "Default model beta" }),
    );
    const a = await screen.findByLabelText("Concurrent steps · alpha");
    const b = screen.getByLabelText("Concurrent steps · beta");
    fireEvent.change(a, { target: { value: "2" } });
    fireEvent.change(b, { target: { value: "3" } });
    fireEvent.click(screen.getByRole("button", { name: "Review changes" }));
    fireEvent.click(
      screen.getByRole("button", { name: "Save model defaults" }),
    );
    await screen.findByText(/Model settings changed on the server/);
    const reset = screen.getByRole("button", { name: "Use saved selection" });
    await waitFor(() => expect(reset).toBeEnabled());
    expect(
      screen.queryByRole("button", { name: "Save scheduling limits" }),
    ).not.toBeInTheDocument();
    fireEvent.click(reset);
    expect(a).toHaveValue(2);
    expect(b).toHaveValue(3);
    fireEvent.click(screen.getByRole("button", { name: "Review changes" }));
    expect(
      screen.getByRole("button", { name: "Save scheduling limits" }),
    ).toBeEnabled();
    expect(
      screen.queryByRole("button", { name: "Save model defaults" }),
    ).not.toBeInTheDocument();
    expect(requests.filter((r) => r.method === "PUT")).toHaveLength(1);
  });

  it("preserves a draft on a stale revision and reloads the saved value before reset", async () => {
    let changed = false;
    renderApplication("/operations/settings", {
      capabilities: ["user", "operations"],
      server: {
        ...common,
        "GET /v1/operations/settings/models": () =>
          response(
            { defaultModel: "alpha", roles: changed ? { worker: "beta" } : {} },
            changed ? "2" : "1",
          ),
        "PUT /v1/operations/settings/models": () => {
          changed = true;
          return preconditionFailed();
        },
      },
    });
    const model = await screen.findByRole("radio", {
      name: "Default model beta",
    });
    fireEvent.click(model);
    fireEvent.click(screen.getByRole("button", { name: "Review changes" }));
    fireEvent.click(
      screen.getByRole("button", { name: "Save model defaults" }),
    );
    expect(
      await screen.findByText(/Model settings changed on the server/),
    ).toBeInTheDocument();
    expect(model).toBeChecked();
    expect(
      screen.getByRole("button", { name: "Save model defaults" }),
    ).toBeDisabled();
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Refresh from server" }),
      ).not.toBeDisabled(),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Use saved selection" }),
    );
    expect(
      screen.getByRole("radio", { name: "Default model alpha" }),
    ).toBeChecked();
    fireEvent.click(screen.getByText("Models by role"));
    expect(screen.getByRole("combobox", { name: "Worker model" })).toHaveValue(
      "beta",
    );
  });
});
