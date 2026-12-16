import { readFileSync } from "node:fs";
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { parse, stringify } from "yaml";
import transforms from "../../../../api/testdata/server-operation-transforms.json";
import { conformsTo } from "../../api/contract";
import { renderWithAPI, testSession } from "../../test/render";
import { StudioRoute } from ".";
import { at, patchDraft, readDraft, record, starter } from "./document";
import { operationFor, operations } from "../../api/operation-catalog";
import { OperationPicker } from "./operation-picker";
import { addOperation, operationIssues } from "./operations";
import { validateDraft } from "./validation";

const join = readFileSync(
  "../internal/config/testdata/server-operations/workflows/join.yaml",
  "utf8",
);
const mount = () =>
  renderWithAPI(null, {
    path: "/catalog/studio",
    session: testSession(),
    routes: [{ path: "/catalog/studio", element: <StudioRoute /> }],
  });
const click = (name: string) =>
  fireEvent.click(screen.getByRole("button", { name }));
function apply(source: string) {
  click("YAML");
  fireEvent.change(screen.getByLabelText("Authored YAML"), {
    target: { value: source },
  });
  click("Apply YAML");
}
function yaml() {
  return (screen.getByLabelText("Authored YAML") as HTMLTextAreaElement).value;
}

describe("Server operation catalog", () => {
  it("retains the author when editing an optional second question", () => {
    mount();
    apply(readFileSync("../testdata/human-input/author.yaml", "utf8"));
    fireEvent.click(screen.getByRole("button", { name: /^copy\s*Entry/ }));
    expect(screen.getByLabelText("Decision to clarify")).toHaveValue(
      "Which report format?",
    );
    fireEvent.change(screen.getByLabelText("Maximum questions"), {
      target: { value: "2" },
    });
    click("Add choice");
    fireEvent.blur(screen.getByLabelText("Choice 4"), {
      target: { value: "summary" },
    });
    const stage = parse(yaml()).spec.stages.copy;
    expect(stage.askHuman).toEqual({
      question: "Which report format?",
      options: ["markdown", "json", "both", "summary"],
      timeoutSeconds: 3600,
      maxQuestions: 2,
    });
    expect(stage.planner).toBe("passthrough@1");
  });

  it("edits a question, rewires both result flags together and preserves the exact producer", () => {
    mount();
    apply(readFileSync("../testdata/human-input/workflow.yaml", "utf8"));
    fireEvent.click(screen.getByRole("button", { name: /^decide\s*Entry/ }));
    expect(screen.getByLabelText("Question")).toHaveValue(
      "Which report format?",
    );
    fireEvent.click(screen.getByLabelText("Both"));
    const current = () => parse(yaml()).spec;
    expect(current().stages.decide.operation.arguments.options.value).toBe(
      "markdown,json",
    );
    fireEvent.click(screen.getByRole("button", { name: /^compare\s*openapi/ }));
    const choice = () => screen.getByLabelText("Report format");
    fireEvent.change(choice(), { target: { value: "" } });
    expect(current().stages.compare.result.artifacts.diff.required).toBe(true);
    fireEvent.change(choice(), { target: { value: "decide" } });
    const result = current().stages.compare.result.artifacts;
    expect(result.diff.required).toBe(false);
    expect(result.report.required).toBe(false);
    expect(result.report.from).toEqual({
      namespace: "compared",
      name: "report",
    });
    expect(
      validateDraft(readDraft(yaml())).filter((p) => p.severity === "error"),
    ).toEqual([]);
  });

  it("offers exactly the action and retained comparison paths for a research update", () => {
    const op = operationFor("apply-action-result@1")!;
    expect(op.inputs).toHaveLength(2);
    for (const [index, names] of [
      ["decision", "result", "source", "state"],
      ["comparison", "selection", "source", "state", "tree"],
    ].entries()) {
      const { draft, path } = addOperation(starter("Workflow"), op, index);
      const stage = record(at(draft.value, path));
      const wires = record(record(stage.context).artifacts);
      expect(Object.keys(wires).sort()).toEqual(names);
      expect(operationIssues(stage)).toEqual([]);
      const other = index === 0 ? "selection" : "decision";
      expect(
        operationIssues({
          ...stage,
          context: { artifacts: { ...wires, [other]: { required: true } } },
        }),
      ).not.toEqual([]);
    }
  });
  it("keeps the manifest separate from required named files", () => {
    const source = parse(transforms["manifest-check@1"]);
    source.spec.stages = {};
    const op = operationFor("manifest-check@1")!;
    const { draft, path } = addOperation(readDraft(stringify(source)), op, 0);
    const stage = record(at(draft.value, path));
    const files = record(record(stage.context).artifacts);
    expect(Object.keys(files)).toEqual(["manifest", "source"]);
    const subset = {
      ...stage,
      operation: {
        ref: op.ref,
        arguments: { mode: { source: "literal", value: "subset" } },
      },
      context: { artifacts: { ...files, manifest: { required: false } } },
    };
    expect(operationIssues(subset)).toEqual([]);
    expect(operationIssues({ ...stage, context: subset.context })).not.toEqual(
      [],
    );
    expect(
      operationIssues({
        ...subset,
        operation: {
          ref: op.ref,
          arguments: { mode: { source: "literal", value: "unknown" } },
        },
      }),
    ).not.toEqual([]);
    expect(operationIssues(stage)).toEqual([]);
    for (const bad of [
      { manifest: files.manifest },
      { source: files.source },
      { ...files, other: { required: false } },
    ]) {
      expect(
        operationIssues({ ...stage, context: { artifacts: bad } }),
      ).toContain(
        "Check incoming file names and required flags against the selected inputs.",
      );
    }
  });
  it("composes one required material set into Markdown", () => {
    const shared = parse(transforms["document-compose@3"]);
    const op = operationFor("document-compose@3")!;
    const start = { ...shared, spec: { ...shared.spec, stages: {} } };
    const { draft, path } = addOperation(readDraft(stringify(start)), op, 0);
    const stage = record(at(readDraft(draft.source).value, path));
    expect(stage.operation).toEqual(shared.spec.stages.transform.operation);
    expect(stage.context).toEqual(shared.spec.stages.transform.context);
    const set = record(record(stage.context).artifacts);
    expect(
      operationIssues({
        ...stage,
        context: { artifacts: { ...set, extra: { required: true } } },
      }),
    ).not.toEqual([]);
    const named = addOperation(readDraft(stringify(start)), op, 1);
    const other = record(at(named.draft.value, named.path));
    expect(record(record(other.context).artifacts)).not.toHaveProperty(
      "materials",
    );
    expect(operationIssues(other)).toEqual([]);
    expect(operationIssues(stage)).toEqual([]);
    expect(
      operationIssues({ ...stage, context: { artifacts: {} } }),
    ).not.toEqual([]);
  });
  it("round-trips the JSON field merge and flags a missing side or a non-JSON result", () => {
    const shared = parse(transforms["json-merge@1"]);
    const op = operationFor("json-merge@1")!;
    const start = { ...shared, spec: { ...shared.spec, stages: {} } };
    const { draft, path } = addOperation(readDraft(stringify(start)), op, 0);
    const stage = record(at(readDraft(draft.source).value, path));
    expect(stage.operation).toEqual(shared.spec.stages.merge.operation);
    expect(stage.context).toEqual(shared.spec.stages.merge.context);
    expect(operationIssues(stage)).toEqual([]);
    const inputs = shared.spec.stages.merge.context.artifacts;
    expect(
      operationIssues({
        ...stage,
        context: { artifacts: { base: inputs.base, left: inputs.left } },
      }),
    ).not.toEqual([]);
    const changed = patchDraft(
      draft,
      [...path, "result", "artifacts", "document", "mediaTypes"],
      ["application/yaml"],
    );
    expect(operationIssues(record(at(changed.value, path)))).not.toEqual([]);
  });
  it("authors the exact shared comparison accepted by the Server loader", () => {
    const expected = parse(transforms["artifact-text-diff@1"]);
    const start = structuredClone(expected);
    start.spec.stages = {};
    mount();
    expect(screen.getByLabelText("Planner")).toBeVisible();
    expect(screen.queryByText("Change operation")).toBeNull();
    apply(stringify(start));
    click("+ Server operation");
    expect(screen.getByLabelText("Operation")).toHaveValue(
      "artifact-text-diff@1",
    );
    click("Add operation");
    expect(screen.queryByLabelText("Planner")).toBeNull();
    fireEvent.blur(screen.getByLabelText("Objective"), {
      target: { value: expected.spec.stages.transform.objective },
    });
    fireEvent.change(screen.getByLabelText("Bind workflow output"), {
      target: { value: "patch" },
    });
    expect(parse(yaml())).toEqual(expected);
    expect(validateDraft(readDraft(yaml()))).toEqual([]);
  });
  it("keeps the original merge and untouched YAML on cancel, then edits only the exact ref", async () => {
    const { user } = mount();
    const source = "# Keep this comment\n" + transforms["document-merge@2"];
    const path = ["spec", "stages", "merge"];
    const input = patchDraft(readDraft(source), [...path, "future"], {
      key: "kept",
    });
    apply(input.source);
    const node = Array.from(
      document.querySelectorAll(".studio-node-select"),
    ).find((n) => n.textContent?.includes("document-merge@2"))!;
    fireEvent.click(node);
    click("Change operation");
    const dialog = within(screen.getByRole("dialog"));
    expect(dialog.getByLabelText("Operation")).toHaveValue("document-merge@2");
    await user.type(dialog.getByLabelText("Find an operation"), "merge@2");
    await user.keyboard("{Escape}");
    expect(yaml()).toBe(input.source);
    click("Change operation");
    fireEvent.change(screen.getByLabelText("Operation"), {
      target: { value: "document-apply@1" },
    });
    click("Use operation");
    expect(screen.getByText(/Check incoming file/)).toBeVisible();
    expect(yaml()).toContain("# Keep this comment");
    expect(parse(yaml())).toEqual(
      patchDraft(input, [...path, "operation", "ref"], "document-apply@1")
        .value,
    );
  });
  it("shows a map preview, adds optional results and keeps the preview on cancellation", () => {
    mount();
    apply(join);
    const node = Array.from(
      document.querySelectorAll(".studio-node-select"),
    ).find((n) => n.textContent?.includes("sitemap-reconcile@1"))!;
    fireEvent.click(node);
    expect(screen.getByText(/live map stays unchanged/)).toBeVisible();
    click("Change operation");
    fireEvent.change(screen.getByLabelText("Operation"), {
      target: { value: "sitemap-apply@1" },
    });
    expect(screen.getByText(/Updates the Project map/)).toBeVisible();
    click("Cancel");
    expect(yaml()).toBe(join);
    click("Add result report");
    const stage = parse(yaml()).spec.stages["join-api"];
    expect(stage.operation.ref).toBe("sitemap-reconcile@1");
    expect(stage.result.artifacts.report.from).toEqual({
      namespace: "join-api",
      name: "report",
    });
    expect(operationIssues(stage)).toEqual([]);
  });
  it("distinguishes preview and writes and preserves gates and arguments", () => {
    let draft = readDraft(join);
    const p = ["spec", "stages", "join-api"];
    draft = patchDraft(draft, [...p, "resultGate"], { future: true });
    const changed = patchDraft(
      draft,
      [...p, "operation", "ref"],
      "artifact-copy@1",
    );
    const stage = record(at(changed.value, p));
    expect(stage.resultGate).toEqual({ future: true });
    expect(record(stage.operation).arguments).toEqual(
      at(draft.value, [...p, "operation", "arguments"]),
    );
    expect(operationIssues(stage).join(" ")).toMatch(/argument names/);
    expect(operationFor("sitemap-reconcile@1")!.write).toBe("");
    expect(
      operations
        .filter((o) => o.write)
        .map((o) => o.ref)
        .sort(),
    ).toEqual(["document-apply@1", "publish-findings@1", "sitemap-apply@1"]);
  });
  it("offers every exact selector, preserves both merges and separates comparison and research choices", async () => {
    const user = userEvent.setup(),
      choose = vi.fn();
    render(<OperationPicker choose={choose} />);
    click("+ Server operation");
    expect(screen.getAllByRole("option")).toHaveLength(operations.length);
    for (const op of operations)
      expect(
        conformsTo("ServerOperationConfig", { ref: op.ref, arguments: {} }),
      ).toBe(true);
    const refs = operations.map((op) => op.ref);
    expect(refs).not.toContain("document-merge@1");
    expect(refs).not.toContain("audit-report-diff@1");
    expect(
      operations.filter((op) => op.group === "Compare").map((op) => op.title),
    ).toEqual(["Text", "Source", "OpenAPI"]);
    expect(refs.some((ref) => ref.startsWith("research-"))).toBe(false);
    expect(
      operationFor("evaluate-rules@1")!.inputs.map((group) =>
        group.map((slot) => slot.name),
      ),
    ).toEqual([
      ["menu", "registry", "rules", "vocabulary"],
      ["menu", "registry", "rules"],
    ]);
    await user.type(
      screen.getByLabelText("Find an operation"),
      "publish-findings",
    );
    expect(screen.getByText(/already committed/)).toBeVisible();
    await user.selectOptions(screen.getByLabelText("Input group"), "1");
    click("Add operation");
    expect(choose).toHaveBeenCalledWith(operationFor("publish-findings@1"), 1);
  });
  it("uses a mandatory vocabulary only for typed rules", () => {
    const op = operationFor("evaluate-rules@1")!;
    for (const index of [0, 1]) {
      const next = addOperation(starter("Workflow"), op, index);
      const stage = record(at(next.draft.value, next.path));
      const inputs = record(record(stage.context).artifacts);
      expect(operationIssues(stage)).toEqual([]);
      if (index === 0) {
        expect(record(inputs.vocabulary).required).toBe(true);
        record(inputs.vocabulary).required = false;
        expect(operationIssues(stage).length).toBeGreaterThan(0);
      } else {
        expect(inputs).not.toHaveProperty("vocabulary");
      }
    }
  });
  it("round-trips both publication alternatives and zero-output map stages", () => {
    const source = starter("Workflow");
    for (const [ref, index] of [
      ["publish-findings@1", 0],
      ["publish-findings@1", 1],
      ["sitemap-reconcile@1", 0],
      ["sitemap-apply@1", 0],
    ] as const) {
      const next = addOperation(source, operationFor(ref)!, index);
      const stage = record(at(next.draft.value, next.path));
      expect(stage.result).toEqual({ artifacts: {} });
      expect(operationIssues(stage)).toEqual([]);
      if (ref === "publish-findings@1")
        expect(Object.keys(record(record(stage.context).artifacts))).toEqual(
          index === 0 ? ["candidates", "evidence"] : ["materials"],
        );
    }
  });
  it("keeps optional baselines restricted to text and OpenAPI and rejects mismatched results", () => {
    for (const op of operations.filter((op) => op.group === "Compare")) {
      const added = addOperation(starter("Workflow"), op, 0);
      const stage = record(at(added.draft.value, added.path));
      expect(
        Object.hasOwn(record(record(stage.context).artifacts), "before"),
      ).toBe(op.ref === "source-diff@1");
      const invalid = patchDraft(
        added.draft,
        [
          ...added.path,
          "result",
          "artifacts",
          op.outputs[0]!.name,
          "mediaTypes",
        ],
        ["image/png"],
      );
      expect(
        operationIssues(record(at(invalid.value, added.path))).join(" "),
      ).toContain("media types");
    }
  });
});
