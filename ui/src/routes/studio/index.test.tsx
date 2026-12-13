import { screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { StudioRoute } from ".";
import { fakeServer } from "../../test/fake-server";
import { failure, json } from "../../test/responses";
import drafts from "../../../../api/testdata/workflow-draft-checks.json";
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

describe("explicit Workflow draft checks", () => {
  const button = () => screen.getByRole("button", { name: "Validate" });
  it("checks only applied YAML once, clears on typing and publishes an unchecked revision", async () => {
    const calls: string[] = [];
    const { user } = mount({
      session: testSession(["operations"]),
      server: fakeServer({
        "POST /v1/workflows/validate": async ({ request }) => {
          expect(request.headers.has("idempotency-key")).toBe(false);
          calls.push((await request.json()).manifestYaml);
          return json({ valid: true });
        },
        "POST /v1/workflows": () => json(workflowResource("checked"), 201),
      }),
    });
    const edit = async (value: string) => {
      await user.click(screen.getByRole("button", { name: "YAML" }));
      fireEvent.change(screen.getByLabelText("Authored YAML"), {
        target: { value },
      });
    };
    await user.click(screen.getByRole("button", { name: "YAML" }));
    const source =
      (screen.getByLabelText("Authored YAML") as HTMLTextAreaElement).value +
      "\n# one\n";
    await edit(source);
    await user.click(button());
    expect(
      screen.getByText(/Apply or revert edits before a Server check/),
    ).toBeVisible();
    expect(calls).toEqual([]);
    await user.click(screen.getByRole("button", { name: "Apply YAML" }));
    await user.click(button());
    await screen.findByText(/Server check passed/);
    await edit(source + "# two\n");
    expect(screen.queryByText(/Server check passed/)).toBeNull();
    await user.click(screen.getByRole("button", { name: "Apply YAML" }));
    await user.click(screen.getByRole("button", { name: "Publish" }));
    await screen.findByRole("link", { name: "Open published version" });
    expect(calls).toEqual([source]);
  });
  it("clears the catalog verdict before an inspector field commits on blur", async () => {
    const { user } = mount({
      session: testSession(["operations"]),
      server: fakeServer({
        "POST /v1/workflows/validate": () => json({ valid: true }),
      }),
    });
    await user.click(button());
    await screen.findByText(/Server check passed/);
    fireEvent.input(screen.getByLabelText("Objective"), {
      target: { value: "Typing" },
    });
    expect(screen.queryByText(/Server check passed/)).toBeNull();
  });
  it("discards a late reply even when undo restores the same YAML", async () => {
    let finish!: (response: Response) => void;
    const { user, unmount } = mount({
      session: testSession(["operations"]),
      server: fakeServer({
        "POST /v1/workflows/validate": () =>
          new Promise((resolve) => {
            finish = resolve;
          }),
      }),
    });
    await user.click(button());
    await user.click(screen.getByRole("button", { name: "+ Stage" }));
    await user.click(screen.getByRole("button", { name: "Undo" }));
    finish(json({ valid: true }));
    await user.click(button());
    expect(screen.queryByText(/Server check passed/)).toBeNull();
    unmount();
    finish(json({ valid: true }));
  });
  it("leaves a failed request unconfirmed and lets the user retry explicitly", async () => {
    let attempts = 0;
    const { user } = mount({
      session: testSession(["operations"]),
      server: fakeServer({
        "POST /v1/workflows/validate": () => {
          if (++attempts === 1) throw new TypeError("disconnected");
          return json({
            valid: false,
            issue: {
              code: "invalid_workflow",
              message: "Choose an installed template.",
              path: "spec.stages.start.agents.builder.template",
            },
          });
        },
      }),
    });
    await user.click(button());
    await screen.findByText(/Server check unconfirmed/);
    expect(attempts).toBe(1);
    await user.click(button());
    await screen.findByText(/Server check failed.*agents.builder.template/);
    expect(attempts).toBe(2);
  });
  it("validates locally without Operations", async () => {
    const check = vi.fn(() => json({ valid: true }));
    const { user } = mount({
      server: fakeServer({ "POST /v1/workflows/validate": check }),
    });
    await user.click(button());
    expect(screen.getByText(/warnings in local checks/)).toBeVisible();
    expect(check).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Publish" })).toBeNull();
  });
});

describe("shared Workflow graph and execution checks", () => {
  const click = (name: string | RegExp) =>
    fireEvent.click(screen.getByRole("button", { name }));
  const apply = (source: string) => {
    click("YAML");
    fireEvent.change(screen.getByLabelText("Authored YAML"), {
      target: { value: source },
    });
    click("Apply YAML");
    click(/^Problems/);
  };
  const clean = () =>
    expect(screen.getByText("0 errors · 0 warnings (local)")).toBeVisible();

  it.each(drafts.cases.filter((c) => c.local))(
    "reports $name offline and clears it on undo",
    ({ before, after, local }) => {
      const unexpected = vi.fn(() => {
        throw new TypeError("offline");
      });
      mount({
        session: testSession(["operations"]),
        server: fakeServer({
          "POST /v1/workflows/validate": unexpected,
          "POST /v1/workflows": unexpected,
        }),
      });
      apply(drafts.workflow);
      clean();
      apply(drafts.workflow.replace(before, after));
      expect(screen.getByText(local, { exact: false })).toBeVisible();
      click("Undo");
      clean();
      expect(screen.queryByText(local, { exact: false })).toBeNull();
      click("YAML");
      expect(screen.getByLabelText("Authored YAML")).toHaveValue(
        drafts.workflow,
      );
      expect(unexpected).not.toHaveBeenCalled();
    },
  );

  it.each(drafts.cases.filter((c) => !c.local))(
    "checks $name only on request",
    async ({ before, after, path }) => {
      const source = drafts.workflow.replace(before, after);
      const calls: string[] = [];
      mount({
        session: testSession(["operations"]),
        server: fakeServer({
          "POST /v1/workflows/validate": async ({ request }) => {
            calls.push((await request.json()).manifestYaml);
            return json({
              valid: false,
              issue: {
                code: "invalid_workflow",
                message: "Check this selection.",
                path,
              },
            });
          },
          "POST /v1/workflows": async ({ request }) => {
            calls.push((await request.json()).manifestYaml);
            return failure(400, "invalid_request");
          },
        }),
      });
      apply(source);
      clean();
      expect(calls).toEqual([]);
      click("Validate");
      expect(await screen.findByText(/Server check failed/)).toHaveTextContent(
        path,
      );
      expect(calls).toEqual([source]);
      click("Publish");
      await screen.findByRole("alert");
      expect(calls).toEqual([source, source]);
      click("Undo");
      expect(screen.queryByText(/Server check failed/)).toBeNull();
      clean();
    },
  );
});
