import { screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { RunDraftStoreContext } from "../../run-drafts/context";
import { RunDraftMemoryStore } from "../../run-drafts/memory";
import { workflowResource } from "../../test/builders-execution";
import { renderWithAPI } from "../../test/render";
import { WorkflowRunForm } from "./run-form";

for (const projectId of [undefined, "project_example"]) {
  it(`links Operations back to the exact ${projectId ? "Project" : "standalone"} draft from an ambient list route`, async () => {
    const workflow = workflowResource("docs-reader", "1", {
      mcpRequirements: {
        required: true,
        totalConsumers: 1,
        truncated: false,
        consumers: [
          { stage: "inspect", logicalAgent: "reader", tools: ["docs-lookup"] },
        ],
      },
    });
    const view = renderWithAPI(
      <RunDraftStoreContext.Provider
        value={new RunDraftMemoryStore("user_local")}
      >
        <WorkflowRunForm
          workflow={workflow}
          {...(projectId ? { projectId } : {})}
        />
      </RunDraftStoreContext.Provider>,
      {
        path: projectId
          ? "/projects/project_example/workflows"
          : "/catalog/workflows",
      },
    );
    await view.user.click(
      await screen.findByRole("link", {
        name: "Set up a connection in Operations",
      }),
    );
    expect(view.router.state.location.state).toEqual({
      returnTo: projectId
        ? "/projects/project_example/workflows/docs-reader/1/run"
        : "/catalog/workflows/docs-reader/1#workflow-run-setup",
    });
  });
}
