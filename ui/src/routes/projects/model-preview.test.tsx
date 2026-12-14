import { screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { it, expect } from "vitest";
import { renderWithAPI } from "../../test/render";
import { fakeServer } from "../../test/fake-server";
import { failure, json, preconditionFailed } from "../../test/responses";
import { renderStart } from "../checks/start/test-support";
import { top10, sourceZip } from "../checks/start/test-fixtures";
import { ModelPreview, useModelPreview } from "./model-preview";
function preview(id: string, digit: string) {
  return json({
    projectRevision: "1",
    available: true,
    source: "server",
    modelLimits: { [id]: 1, cloud: 4 },
    profiles: {
      [id]: { base: ["worker.server"], alternatives: [] },
      cloud: {
        base: ["compactor.workflow"],
        alternatives: ["planner.workflow"],
      },
    },
    digest: "sha256:" + digit.repeat(64),
  });
}
it("keeps check inputs, refreshes a stale preview and requires confirmation before retry", async () => {
  const bodies: string[] = [];
  const { user } = renderStart(
    "/checks/new?project=project_shop&type=source-review",
    {
      profiles: [top10],
      materials: [sourceZip],
      preview: (_, url) => {
        expect(url.searchParams.get("auditProfile")).toBe("source-review@1");
        return bodies.length === 0
          ? preview("local", "a")
          : preview("new-model", "b");
      },
      create: async (request) => {
        bodies.push((await request.json()).expectedModelSelectionDigest);
        return preconditionFailed();
      },
    },
  );
  expect(await screen.findByText("local")).toBeVisible();
  expect(screen.getByText(/Possible continuation/)).toBeVisible();
  expect(screen.getByText("compactor from workflow")).toBeVisible();
  const save = screen.getByRole("button", { name: "Save as draft" });
  await user.click(save);
  expect(await screen.findByText("new-model")).toBeVisible();
  expect(save).toBeDisabled();
  await user.click(
    screen.getByRole("button", { name: "Confirm updated models" }),
  );
  await user.click(save);
  await waitFor(() =>
    expect(bodies).toEqual([
      "sha256:" + "a".repeat(64),
      "sha256:" + "b".repeat(64),
    ]),
  );
});
function Selector() {
  const [selector, change] = useState("first@1");
  const p = useModelPreview("project_shop", "workflow", selector);
  return (
    <>
      <button onClick={() => change("next@1")}>Next</button>
      <button disabled={p.blocked}>Submit</button>
      <ModelPreview preview={p} />
    </>
  );
}
it("abandons a slow selector and retries only the current preview", async () => {
  let resolve!: (r: Response) => void;
  const slow = new Promise<Response>((r) => {
    resolve = r;
  });
  let attempts = 0;
  const { user } = renderWithAPI(<Selector />, {
    server: fakeServer({
      "GET /v1/projects/{projectId}/model-selection": ({ url }) =>
        url.searchParams.get("workflow") === "first@1"
          ? slow
          : ++attempts === 1
            ? failure(400, "invalid_request")
            : preview("fresh", "f"),
    }),
  });
  await user.click(screen.getByText("Next"));
  await screen.findByText("Retry model preview");
  resolve(preview("abandoned", "a"));
  expect(screen.getByText("Submit")).toBeDisabled();
  await user.click(screen.getByText("Retry model preview"));
  expect(await screen.findByText("fresh")).toBeVisible();
  expect(screen.queryByText("abandoned")).toBeNull();
  expect(screen.getByText("Submit")).toBeEnabled();
});
