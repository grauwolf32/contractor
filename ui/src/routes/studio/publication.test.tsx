import { fireEvent, screen } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { WorkflowPublication } from "./publication";
import { renderWithAPI, testSession } from "../../test/render";
import { fakeServer } from "../../test/fake-server";
import { failure, json } from "../../test/responses";
import { workflowResource } from "../../test/builders-execution";
import { publishWorkflow, validateWorkflowDraft } from "../../api/workflows";
import { testAPI } from "../../test/render";

const resource = workflowResource("published");
function Harness({
  onPublished = vi.fn(),
}: {
  onPublished?: (source: string, generation: number) => void;
}) {
  const [source, setSource] = useState("kind: Workflow");
  return (
    <>
      <input
        aria-label="Draft source"
        value={source}
        onChange={(event) => setSource(event.target.value)}
      />
      <WorkflowPublication
        source={source}
        generation={0}
        disabled={false}
        onPublished={onPublished}
      />
    </>
  );
}

describe("Workflow publication", () => {
  it("publishes once, refreshes catalog queries and links the confirmed exact version", async () => {
    let finish!: (response: Response) => void;
    const server = fakeServer({
      "POST /v1/workflows": () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    });
    const onPublished = vi.fn();
    const { user, queryClient } = renderWithAPI(
      <Harness onPublished={onPublished} />,
      { server, session: testSession(["user", "operations"]) },
    );
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await user.click(screen.getByRole("button", { name: "Publish" }));
    expect(screen.getByRole("button", { name: "Publishing…" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Draft source"), {
      target: { value: "newer draft" },
    });
    finish(json(resource, 201));
    await screen.findByRole("link", { name: "Open published version" });
    expect(screen.getByLabelText("Draft source")).toHaveValue("newer draft");
    expect(onPublished).toHaveBeenCalledWith("kind: Workflow", 0);
    expect(invalidate).toHaveBeenCalledWith(
      { queryKey: ["evals", "capabilities"] },
      { throwOnError: true },
    );
  });
  it("replays the exact body and key after an unknown outcome even after newer edits", async () => {
    const calls: Array<{ body: string; key: string | null }> = [];
    const server = fakeServer({
      "POST /v1/workflows": async ({ request }) => {
        calls.push({
          body: await request.text(),
          key: request.headers.get("Idempotency-Key"),
        });
        if (calls.length === 1) throw new Error("Connection lost");
        return json(resource, 201);
      },
    });
    const { user } = renderWithAPI(<Harness />, {
      server,
      session: testSession(["operations"]),
    });
    await user.click(screen.getByRole("button", { name: "Publish" }));
    await screen.findByText(/Publication outcome is unknown/);
    fireEvent.change(screen.getByLabelText("Draft source"), {
      target: { value: "newer draft" },
    });
    await user.click(screen.getByRole("button", { name: "Retry publication" }));
    await screen.findByRole("link", { name: "Open published version" });
    expect(calls).toHaveLength(2);
    expect(calls[1]).toEqual(calls[0]);
  });
  it("retains rejected drafts and separates catalog read failure from confirmed publication", async () => {
    let reject = true;
    const server = fakeServer({
      "POST /v1/workflows": () =>
        reject ? failure(409, "configuration_conflict") : json(resource, 201),
    });
    const { user, queryClient } = renderWithAPI(<Harness />, {
      server,
      session: testSession(["operations"]),
    });
    await user.click(screen.getByRole("button", { name: "Publish" }));
    await screen.findByRole("alert");
    expect(screen.getByLabelText("Draft source")).toHaveValue("kind: Workflow");
    expect(
      screen.queryByRole("link", { name: "Open published version" }),
    ).not.toBeInTheDocument();
    reject = false;
    vi.spyOn(queryClient, "invalidateQueries").mockRejectedValue(
      new Error("Read unavailable"),
    );
    await user.click(screen.getByRole("button", { name: "Publish" }));
    await screen.findByText(/Published successfully; catalog refresh failed/);
    expect(
      screen.getByRole("link", { name: "Open published version" }),
    ).toBeVisible();
  });
  it("keeps publication unavailable to readers", () => {
    renderWithAPI(<Harness />, { session: testSession() });
    expect(
      screen.queryByRole("button", { name: "Publish" }),
    ).not.toBeInTheDocument();
  });
  it("bounds the serialized request including escaped multibyte text before dispatch", async () => {
    const { api, server } = testAPI(fakeServer());
    const fetch = vi.spyOn(server, "fetch");
    await expect(
      publishWorkflow(
        api,
        { manifestYaml: "\\\nя".repeat(200000) },
        "oversize",
      ),
    ).rejects.toThrow(/complete publication request/);
    await expect(
      validateWorkflowDraft(
        api,
        "\\\nя".repeat(200000),
        new AbortController().signal,
      ),
    ).rejects.toThrow(/complete draft check request/);
    expect(fetch).not.toHaveBeenCalled();
  });
});
