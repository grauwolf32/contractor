import { screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { StudioRoute } from ".";
import { fakeServer } from "../../test/fake-server";
import { json } from "../../test/responses";
import { workflowResource } from "../../test/builders-execution";
import { saveBlob } from "../../app/download";
import {
  type RenderOptions,
  testSession,
  renderWithAPI,
} from "../../test/render";
vi.mock("../../app/download", () => ({ saveBlob: vi.fn() }));

function mount(options: Pick<RenderOptions, "server" | "session"> = {}) {
  return renderWithAPI(null, {
    path: "/catalog/studio",
    session: testSession(),
    ...options,
    routes: [
      { path: "/catalog/studio", element: <StudioRoute /> },
      { path: "/catalog/workflows", element: <h1>Workflow library</h1> },
    ],
  });
}
describe("studio draft lifecycle", () => {
  it("guards route changes, preserves a cancelled draft, and exports without browser storage", async () => {
    const { user } = mount();
    const storage = vi.spyOn(Storage.prototype, "setItem");
    const objective = screen.getByLabelText("Objective");
    fireEvent.change(objective, { target: { value: "Keep my changes" } });
    fireEvent.blur(objective);
    const unload = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(unload);
    expect(unload.defaultPrevented).toBe(true);
    await user.click(screen.getByRole("link", { name: "Library" }));
    expect(
      screen.getByRole("alertdialog", {
        name: "Discard current draft changes?",
      }),
    ).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(screen.getByLabelText("Objective")).toHaveValue("Keep my changes");
    await user.click(screen.getByRole("button", { name: "Export YAML" }));
    expect(saveBlob).toHaveBeenCalledWith(expect.any(Blob), "untitled.yaml");
    expect(storage).not.toHaveBeenCalled();
    storage.mockRestore();
    await user.click(screen.getByRole("link", { name: "Library" }));
    await screen.findByRole("heading", { name: "Workflow library" });
  });
  it("keeps unapplied invalid YAML recoverable and blocks replacement until a concrete discard", async () => {
    const { user } = mount();
    await user.click(screen.getByRole("button", { name: "YAML" }));
    fireEvent.change(screen.getByLabelText("Authored YAML"), {
      target: { value: "kind: Workflow\nspec: [" },
    });
    await user.click(screen.getByRole("button", { name: "Apply YAML" }));
    expect(screen.getByLabelText("Authored YAML")).toHaveValue(
      "kind: Workflow\nspec: [",
    );
    expect(screen.getByLabelText("Planner")).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "New draft" }));
    await user.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(screen.getByLabelText("Authored YAML")).toHaveValue(
      "kind: Workflow\nspec: [",
    );
    await user.click(screen.getByRole("button", { name: "Revert YAML edits" }));
    expect(screen.getByLabelText("Planner")).not.toBeDisabled();
  });
  it("moves nodes with the keyboard without changing YAML or creating undo history", async () => {
    mount();
    const move = screen.getByRole("button", { name: "Move start" });
    const node = move.closest(".studio-node")!;
    expect(node).toHaveStyle({ left: "370px" });
    fireEvent.keyDown(move, { key: "ArrowRight" });
    expect(node).toHaveStyle({ left: "390px" });
    Object.defineProperty(
      screen.getByLabelText("Scrollable graph canvas"),
      "scrollTo",
      { value: vi.fn() },
    );
    fireEvent.click(screen.getByRole("button", { name: "Auto arrange" }));
    expect(node).toHaveStyle({ left: "370px" });
    expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled();
  });
  it("reports an unreachable added stage and restores the source with undo", async () => {
    const { user } = mount();
    await user.click(screen.getByRole("button", { name: "+ Stage" }));
    expect(screen.getByText(/Stage is unreachable/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() =>
      expect(
        screen.queryByText(/Stage is unreachable/),
      ).not.toBeInTheDocument(),
    );
    await user.click(screen.getByRole("button", { name: "Redo" }));
    expect(screen.getByText(/Stage is unreachable/)).toBeInTheDocument();
  });
});

it("a late publication reply does not mark newer Studio edits as saved", async () => {
  let finish!: (response: Response) => void;
  const { user } = mount({
    session: testSession(["operations"]),
    server: fakeServer({
      "POST /v1/workflows": () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    }),
  });
  await user.click(screen.getByRole("button", { name: "Publish" }));
  const objective = screen.getByLabelText("Objective");
  fireEvent.change(objective, { target: { value: "Newer draft" } });
  fireEvent.blur(objective);
  finish(json(workflowResource("earlier"), 201));
  await screen.findByRole("link", { name: "Open published version" });
  expect(screen.getByLabelText("Objective")).toHaveValue("Newer draft");
  expect(screen.getByText(/Local YAML draft · Unsaved changes/)).toBeVisible();
});
