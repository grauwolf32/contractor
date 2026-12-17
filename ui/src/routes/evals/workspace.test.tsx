import { QueryClient } from "@tanstack/react-query";
import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";

import { queryKeys } from "../../api/query-keys";
import { renderApplication } from "../../test/application";
import { artifactMetadata, project } from "../../test/builders";
import { createEvalFixture } from "../../test/evals-fixture";
import { failure, json, page } from "../../test/responses";
import { evalServer, stubEvalBrowser } from "./test-support";

beforeEach(stubEvalBrowser);

describe("Current evaluation workspaces", () => {
  it("recovers the same workspace creation across collection and setup without creating an experiment", async () => {
    const fixture = createEvalFixture();
    const server = evalServer(fixture);
    const workspace = project("evaluation-new", {
      kind: "evaluation",
      name: "New comparison workspace",
      description: "Shared cases",
    });
    const submissions: { key: string | null; body: unknown }[] = [];
    let created = false;
    server.route("GET /v1/projects", () =>
      json(page(created ? [workspace] : [])),
    );
    server.route("POST /v1/projects", async ({ request }) => {
      submissions.push({
        key: request.headers.get("Idempotency-Key"),
        body: await request.json(),
      });
      created = true;
      if (submissions.length === 1) throw new TypeError("Response lost");
      return json(workspace, 201, { ETag: '"1"' });
    });
    const user = userEvent.setup();
    let view = renderApplication("/evals/workspaces", { server });
    await user.click(
      (await screen.findAllByRole("button", { name: "New workspace" }))[0]!,
    );
    let dialog = screen.getByRole("dialog", {
      name: "New evaluation workspace",
    });
    await user.type(within(dialog).getByLabelText("Name"), workspace.name);
    await user.type(
      within(dialog).getByLabelText("Description"),
      workspace.description,
    );
    await user.click(
      within(dialog).getByRole("button", { name: "Create workspace" }),
    );
    await screen.findByText(/Public API is unavailable/);
    view.unmount();

    view = renderApplication("/evals/new", { server });
    await user.type(
      await screen.findByLabelText("Experiment name"),
      "Keep this draft",
    );
    await user.click(screen.getByRole("button", { name: "New workspace" }));
    dialog = screen.getByRole("dialog", { name: "New evaluation workspace" });
    expect(within(dialog).getByLabelText("Name")).toHaveAttribute(
      "maxlength",
      "160",
    );
    await user.type(within(dialog).getByLabelText("Name"), workspace.name);
    await user.type(
      within(dialog).getByLabelText("Description"),
      workspace.description,
    );
    await user.click(
      within(dialog).getByRole("button", { name: "Create workspace" }),
    );
    await waitFor(() =>
      expect(screen.getByLabelText("Evaluation workspace")).toHaveValue(
        workspace.projectId,
      ),
    );
    expect(screen.getByLabelText("Experiment name")).toHaveValue(
      "Keep this draft",
    );
    expect(
      screen.getByRole("link", { name: "Manage workspace" }),
    ).toHaveAttribute("href", `/evals/workspaces/${workspace.projectId}`);
    expect(submissions).toHaveLength(2);
    expect(submissions[1]).toEqual(submissions[0]);
    expect(submissions[0]!.key).toMatch(/^eval-ui-/);
    expect(server.sent("POST", "/eval-experiments")).toHaveLength(0);
    expect(view.router.state.location.pathname).toBe("/evals/new");
  });

  it("does not reuse a paginated artifact cursor when navigating to a cached workspace", async () => {
    const server = evalServer(createEvalFixture());
    server.route("GET /v1/projects/{projectId}", ({ params }) =>
      json(project(params.projectId ?? "", { kind: "evaluation" }), 200, {
        ETag: '"1"',
      }),
    );
    server.route("GET /v1/projects/{projectId}/runs", () => json(page([])));
    const wrongWorkspaceCursors: string[] = [];
    server.route(
      "GET /v1/projects/{projectId}/artifacts",
      ({ params, url }) => {
        const cursor = url.searchParams.get("cursor");
        if (params.projectId === "workspace-b" && cursor) {
          wrongWorkspaceCursors.push(cursor);
          return failure(
            400,
            "invalid_request",
            "Cursor belongs to another workspace",
          );
        }
        const name = params.projectId + (cursor ? "-page-two" : "-page-one");
        return json(
          page(
            [artifactMetadata("inputs", name)],
            params.projectId === "workspace-a" && !cursor
              ? "workspace-a-next"
              : undefined,
          ),
        );
      },
    );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    queryClient.setQueryData(
      queryKeys.projects.detail("workspace-b"),
      project("workspace-b", { kind: "evaluation" }),
    );
    const view = renderApplication("/evals/workspaces/workspace-a", {
      server,
      queryClient,
    });
    await screen.findByText("inputs/workspace-a-page-one");
    await userEvent.click(
      within(
        screen.getByRole("navigation", { name: "Project Artifact pages" }),
      ).getByRole("button", { name: "Next" }),
    );
    await screen.findByText("inputs/workspace-a-page-two");
    await act(() => view.router.navigate("/evals/workspaces/workspace-b"));
    await screen.findByText("inputs/workspace-b-page-one");
    expect(wrongWorkspaceCursors).toEqual([]);
  });

  it.each([
    "/evals/experiments/experiment-1/overview",
    "/evals/datasets?project=evaluation-1",
  ])("links %s to its current workspace", async (path) => {
    const fixture = createEvalFixture();
    renderApplication(path, { server: evalServer(fixture) });
    const links = await screen.findAllByRole("link", {
      name: "Manage workspace",
    });
    expect(links[0]).toHaveAttribute("href", "/evals/workspaces/evaluation-1");
  });
});
