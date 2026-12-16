import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect } from "vitest";
import { renderApplication } from "../../test/application";
import { project } from "../../test/builders";
import { json, preconditionFailed } from "../../test/responses";
import { fakeAPI } from "./audits/check-test-support";

function open(operator: boolean, conflict = false) {
  const id = "project_model";
  let current = project(id);
  const digest = "sha256:" + "b".repeat(64);
  const models = ["alpha", "beta"].map((id) => ({
    id,
    digest,
    upstreamModel: "test/" + id,
    contextWindowTokens: 128000,
    maxOutputTokens: 8192,
    policies: {
      planner: "planner_" + id + "@1",
      worker: "worker_" + id + "@1",
      audit_completion_worker: "audit_" + id + "@1",
    },
  }));
  const writes: unknown[] = [];
  const { api, requests } = fakeAPI(
    async (request, url) => {
      if (url.pathname === "/v1/projects/" + id) {
        if (request.method === "PATCH") {
          const body = await request.json();
          writes.push({ tag: request.headers.get("If-Match"), body });
          if (conflict) return preconditionFailed();
          current = project(id, {
            revision: String(Number(current.revision) + 1),
            ...(body.modelId ? { modelId: body.modelId } : {}),
          });
        }
        return json(current, 200, { ETag: '"' + current.revision + '"' });
      }
      if (url.pathname === "/v1/projects/" + id + "/model-selection") {
        const effective = current.modelId ?? "alpha";
        return json(
          {
            source: current.modelId ? "project" : "server",
            available: true,
            projectRevision: current.revision,
            ...(current.modelId ? { modelId: current.modelId } : {}),
            selection: {
              defaultModel: effective,
              roles: current.modelId ? {} : { assistant: "beta" },
            },
            modelLimits: current.modelId ? { beta: 4 } : { alpha: 1, beta: 4 },
          },
          200,
          { "Cache-Control": "no-store" },
        );
      }
      if (url.pathname === "/v1/operations/settings/models")
        return json(
          {
            configured: true,
            models,
            selection: { defaultModel: "alpha", roles: { assistant: "beta" } },
            revision: "1",
            catalogDigest: digest,
            updatedAt: "2026-10-21T00:00:00Z",
          },
          200,
          { ETag: '"1:' + digest.slice(7) + '"', "Cache-Control": "no-store" },
        );
      return undefined;
    },
    { capabilities: operator ? ["user", "operations"] : ["user"] },
  );
  renderApplication("/projects/" + id + "/settings", { api });
  return { user: userEvent.setup(), requests, writes };
}
const label = "Model for new runs and checks";
describe("Project model settings", () => {
  it("selects one profile at the current revision and clears it with null", async () => {
    const { user, writes } = open(true);
    const select = await screen.findByLabelText(label);
    expect(await screen.findByText("Assistant · beta")).toBeInTheDocument();
    await user.selectOptions(select, "beta");
    await user.click(screen.getByRole("button", { name: "Save model" }));
    await screen.findByText(/Project model/);
    expect(screen.queryByText("Assistant · beta")).not.toBeInTheDocument();
    await screen.findByText("beta · 4 concurrent steps across all projects");
    await user.selectOptions(select, "");
    await user.click(screen.getByRole("button", { name: "Save model" }));
    await screen.findByText("alpha · 1 concurrent step across all projects");
    expect(await screen.findByText("Assistant · beta")).toBeInTheDocument();
    expect(writes).toEqual([
      { tag: '"1"', body: { modelId: "beta" } },
      { tag: '"2"', body: { modelId: null } },
    ]);
  });
  it("preserves the operator draft on a concurrent edit", async () => {
    const { user, writes } = open(true, true);
    const select = await screen.findByLabelText(label);
    await user.selectOptions(select, "beta");
    await user.click(screen.getByRole("button", { name: "Save model" }));
    await waitFor(() => expect(writes).toHaveLength(1));
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Discard and reload" }),
      ).toBeEnabled(),
    );
    expect(select).toHaveValue("beta");
  });
  it("shows a read-only choice without fetching the administrative catalog", async () => {
    const { requests } = open(false);
    await screen.findByText("alpha · 1 concurrent step across all projects");
    expect(screen.queryByLabelText(label)).toBeNull();
    expect(
      requests.some((r) => r.url.endsWith("/operations/settings/models")),
    ).toBe(false);
  });
});
