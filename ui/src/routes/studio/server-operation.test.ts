import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import publication from "../../../../api/testdata/server-operation-publication.json";
import decision from "../../../../api/testdata/research-decision.json";
import caller from "../../../../api/testdata/workflow-call.json";
import parameterCases from "../../../../api/testdata/parameter-json-bindings.json";
import transforms from "../../../../api/testdata/server-operation-transforms.json";
import cases from "../../../../api/testdata/server-operation-stage-cases.json";
import snapshot from "../../../../api/testdata/server-operation-memory-snapshot.json";
import copied from "../../../../api/testdata/server-operation-artifact-copy.json";
import prepared from "../../../../api/testdata/server-operation-openapi-work.json";
import { conformsTo } from "../../api/contract";
import { at, patchDraft, readDraft, renameBlock, type Path } from "./document";
import { buildGraph } from "./graph";
import { validateDraft } from "./validation";

const source = readFileSync(
  "../internal/config/testdata/server-operations/workflows/join.yaml",
  "utf8",
);

describe("shared server operation stage contract", () => {
  it("keeps the owner's format question wired when renamed and validates both conditional results", () => {
    const draft = readDraft(
      readFileSync("../testdata/human-input/workflow.yaml", "utf8"),
    );
    const errors = (d: typeof draft) =>
      validateDraft(d).filter((p) => p.severity === "error");
    expect(errors(draft)).toEqual([]);
    const renamed = renameBlock(draft, ["spec", "stages", "decide"], "choose");
    expect(errors(renamed)).toEqual([]);
    const output = ["spec", "stages", "compare", "result", "artifacts", "diff"];
    for (const bad of [
      patchDraft(draft, [...output, "required"], true),
      patchDraft(draft, output, null),
      patchDraft(draft, ["spec", "outputs", "report", "required"], true),
      patchDraft(
        draft,
        [
          "spec",
          "stages",
          "compare",
          "operation",
          "arguments",
          "format_from",
          "value",
        ],
        "unknown",
      ),
      patchDraft(
        draft,
        [
          "spec",
          "stages",
          "decide",
          "operation",
          "arguments",
          "options",
          "value",
        ],
        "json,json",
      ),
    ])
      expect(errors(bad).length).toBeGreaterThan(0);
    expect(
      buildGraph(draft).nodes.find((node) => node.title === "decide")?.subtitle,
    ).toContain("Ask owner");
  });
  it("validates the author form without treating it as a comparison", () => {
    const draft = readDraft(
      readFileSync("../testdata/human-input/author.yaml", "utf8"),
    );
    expect(validateDraft(draft).filter((p) => p.severity === "error")).toEqual(
      [],
    );
    for (const [key, value] of Object.entries({
      timeoutSeconds: 86401,
      question: "😀".repeat(513),
      maxQuestions: 3,
      options: ["yes", "no", "no"],
    })) {
      const bad = patchDraft(
        draft,
        ["spec", "stages", "copy", "askHuman", key],
        value,
      );
      expect(
        validateDraft(bad).some(
          (p) => p.severity === "error" && p.path.includes("askHuman"),
        ),
      ).toBe(true);
    }
  });

  it("preserves paired publication bindings and distinct outcomes through a Studio edit", () => {
    const initial = readDraft(publication.workflow);
    const path = ["spec", "stages"];
    const edited = patchDraft(
      initial,
      [...path, "publish", "objective"],
      "Publish the complete review",
    );
    const result = readDraft(edited.source);
    expect(
      validateDraft(result).filter((problem) => problem.severity === "error"),
    ).toEqual([]);
    for (const field of ["operation", "context", "result"]) {
      const expected = at(initial.value, [...path, "publish", field]);
      expect(expected).toBeDefined();
      for (const name of ["publish", "publish-partial"]) {
        expect(at(result.value, [...path, name, field])).toEqual(expected);
      }
    }
    expect(at(result.value, [...path, "publish-partial"])).toEqual(
      at(initial.value, [...path, "publish-partial"]),
    );
    expect(at(result.value, [...path, "publish", "on", "succeeded"])).toEqual({
      succeed: {},
    });
    expect(
      at(result.value, [...path, "publish-partial", "on", "succeeded"]),
    ).toEqual({ fail: {} });
    expect(at(result.value, [...path, "prepare", "on", "failed"])).toEqual({
      next: "publish-partial",
    });
    const aliased = publication.workflow
      .replace("result: {artifacts: {}}", "result: &empty {artifacts: {}}")
      .replace("result: {artifacts: {}}", "result: *empty");
    expect(() => readDraft(aliased)).toThrow(/Expand YAML aliases/);
  });
  it("shows a workflow call with pinned aliases without requiring agents", () => {
    const draft = readDraft(caller.workflow);
    expect(validateDraft(draft).filter((p) => p.severity === "error")).toEqual(
      [],
    );
    expect(
      buildGraph(draft).nodes.some((n) =>
        n.subtitle?.includes("first, second"),
      ),
    ).toBe(true);
    expect(
      validateDraft(
        patchDraft(draft, ["spec", "actions", "first", "workflow"], "floating"),
      ).some((p) => p.severity === "error"),
    ).toBe(true);
  });
  it("requires a complete update or retained comparison", () => {
    const draft = readDraft(transforms["apply-action-result@1"]);
    for (const path of [
      ["spec", "tokenBudget"],
      ["spec", "stages", "seed", "context", "artifacts", "selection"],
    ]) {
      expect(
        validateDraft(patchDraft(draft, path, null)).some(
          (p) => p.severity === "error",
        ),
      ).toBe(true);
    }
  });
  it("binds the same evidence policy to both exits", () => {
    const draft = readDraft(decision.workflow);
    expect(validateDraft(draft).filter((p) => p.severity === "error")).toEqual(
      [],
    );
    for (const [key, value] of [
      ["evidence", "coverage@2"],
      ["calibration", "other"],
      ["origins", "q0=g0,q1=g1"],
      ["origins", "q1=g0,q0=g0,q2=g1,q3=g1,q4=g2,q5=g2,q6=g3,q7=g3"],
    ] as const) {
      const bad = patchDraft(
        draft,
        ["spec", "stages", "exhausted", "operation", "arguments", key, "value"],
        value,
      );
      expect(
        validateDraft(bad).some((p) => p.message.includes("evidence rule")),
      ).toBe(true);
    }
  });
  it("requires nonempty evidence bindings and leaves panel rules to the Server", () => {
    for (const origins of [null, "", "custom=source"]) {
      let draft = readDraft(decision.workflow);
      for (const stage of ["check", "exhausted"]) {
        draft = patchDraft(
          draft,
          [
            "spec",
            "stages",
            stage,
            "operation",
            "arguments",
            "origins",
            "value",
          ],
          origins,
        );
      }
      expect(
        validateDraft(draft).some((p) => p.message.includes("evidence rule")),
      ).toBe(!origins);
    }
    const missing = patchDraft(
      readDraft(decision.workflow),
      ["spec", "stages", "exhausted", "operation"],
      null,
    );
    expect(
      validateDraft(missing).some((p) => p.message.includes("evidence rule")),
    ).toBe(true);
  });
  it("requires a pinned select-action strategy", () => {
    const draft = readDraft(transforms["select-action@1"]);
    const path = [
      "spec",
      "stages",
      "check",
      "operation",
      "arguments",
      "strategy",
    ];
    for (const binding of [
      { source: "literal", value: "adaptive@2" },
      { source: "parameter", name: "strategy" },
    ]) {
      expect(
        validateDraft(patchDraft(draft, path, binding)).some(
          (p) => p.severity === "error",
        ),
      ).toBe(true);
    }
  });
  it.each(Object.entries(transforms))("accepts %s", (ref, workflow) => {
    const draft = readDraft(workflow);
    expect(
      validateDraft(draft).filter((problem) => problem.severity === "error"),
    ).toEqual([]);
    expect(
      buildGraph(draft).nodes.some(
        (n) => n.type === "stage" && n.subtitle?.includes(ref),
      ),
    ).toBe(true);
  });
  it("accepts and displays exact artifact copying without Workers", () => {
    const draft = readDraft(copied.workflow);
    expect(
      validateDraft(draft).filter((problem) => problem.severity === "error"),
    ).toEqual([]);
    expect(
      buildGraph(draft).nodes.find((node) => node.type === "stage")?.subtitle,
    ).toContain("artifact-copy@1");
  });
  it("accepts and displays passive OpenAPI preparation without Workers", () => {
    const draft = readDraft(prepared.workflow);
    expect(
      validateDraft(draft).filter((problem) => problem.severity === "error"),
    ).toEqual([]);
    expect(
      buildGraph(draft).nodes.find((node) => node.type === "stage")?.subtitle,
    ).toContain("openapi-prepare-work@1");
  });
  it.each(cases.cases)(
    "checks $name against the local catalog",
    ({ path, value, valid }) => {
      const draft = patchDraft(
        readDraft(source),
        ["spec", "stages", "join-api", ...path],
        value,
      );
      expect(
        buildGraph(draft).nodes.some((node) => node.type === "stage"),
      ).toBe(true);
      expect(validateDraft(draft).some((p) => p.severity === "error")).toBe(
        !valid,
      );
    },
  );

  it("labels the operation in the graph", () => {
    const stage = buildGraph(readDraft(source)).nodes.find(
      (node) => node.type === "stage",
    );
    expect(stage?.subtitle).toContain("sitemap-reconcile@1");
  });
});

describe("private research input", () => {
  const draft = readDraft(transforms["parameter-to-artifact@1"]);
  const handoff = ["spec", "stages", "handoff"];
  const args = [...handoff, "operation", "arguments"];
  const result = [...handoff, "result", "artifacts"];
  const collected = [...result, "collected"];
  const check = (path: Path, value: unknown, expected: Path = path) => {
    const problems = validateDraft(patchDraft(draft, path, value));
    expect(
      problems.filter((p) => p.severity === "error").map((p) => p.path),
    ).toContainEqual(expected);
  };

  it("uses the public operation and allows any valid consumer stage name", () => {
    expect(
      conformsTo(
        "ServerOperationConfig",
        at(draft.value, [...handoff, "operation"]),
      ),
    ).toBe(true);
    const changed = renameBlock(
      draft,
      ["spec", "stages", "select"],
      "interpret",
    );
    expect(
      validateDraft(changed).filter((p) => p.severity === "error"),
    ).toEqual([]);
  });

  it.each(parameterCases)(
    "matches the Server for $name",
    ({ parameter, binding, required, valid }) => {
      const changed = patchDraft(
        patchDraft(draft, ["spec", "parameters"], {
          [parameter]: { required },
        }),
        [...args, "collected", "name"],
        binding,
      );
      expect(validateDraft(changed).every((p) => p.severity !== "error")).toBe(
        valid,
      );
    },
  );
  it("isolates the configured parameter independently of the result slot", () => {
    const input = patchDraft(
      patchDraft(draft, ["spec", "parameters"], {
        payload: { required: true },
      }),
      [...args, "collected", "name"],
      "payload",
    );
    expect(validateDraft(input).filter((p) => p.severity === "error")).toEqual(
      [],
    );
    const reused = [
      "spec",
      "stages",
      "select",
      "operation",
      "arguments",
      "strategy",
    ];
    const changed = patchDraft(input, reused, {
      source: "parameter",
      name: "payload",
    });
    expect(
      validateDraft(changed)
        .filter((p) => p.severity === "error")
        .map((p) => p.path),
    ).toContainEqual(reused);
  });

  it("requires the declared entry stage and one mandatory string parameter", () => {
    const renamed = renameBlock(draft, handoff, "other");
    expect(
      validateDraft(renamed)
        .filter((p) => p.severity === "error")
        .map((p) => p.path),
    ).toContainEqual(["spec", "stages", "other", "operation", "ref"]);
    check(["spec", "entryStage"], "select", [...handoff, "operation", "ref"]);
    check(["spec", "parameters"], {}, ["spec", "parameters", "collected"]);
    check(["spec", "parameters", "collected"], { required: false });
    check(["spec", "parameters", "collected"], {
      required: true,
      default: "[]",
    });
    check([...handoff, "on", "succeeded"], { succeed: {} });
    for (const gate of ["actionGate", "resultGate"])
      check([...handoff, gate], { artifact: "collected" }, [
        ...handoff,
        "on",
        "succeeded",
      ]);
    check([...handoff, "session"], "shared", [...handoff, "operation"]);
    check([...handoff, "planner"], "passthrough@1", [...handoff, "operation"]);
  });

  it("rejects a fallback, conversion, upload, or extra parameter read", () => {
    const binding = { source: "parameter", name: "collected" };
    for (const invalid of [
      { source: "literal", value: "[]" },
      { source: "artifact", name: "collected" },
      { ...binding, name: "other" },
      { ...binding, default: "[]" },
      { ...binding, optional: true },
      { ...binding, parse: "integer" },
    ])
      check(args, { collected: invalid });
    check(args, {});
    check(args, { collected: binding, other: { ...binding } });
    check([...handoff, "context"], {
      artifacts: {
        extra: { namespace: "inputs", name: "collected", required: true },
      },
    });
    check(
      ["spec", "stages", "select", "operation", "arguments", "strategy"],
      binding,
    );
  });

  it("keeps a single required exact JSON result private", () => {
    check(result, {});
    check([...result, "other"], at(draft.value, collected), result);
    check([...collected, "required"], false, result);
    check([...collected, "mediaTypes"], ["text/plain"], result);
    check(
      [...collected, "mediaTypes"],
      ["application/json", "text/plain"],
      result,
    );
    check(
      [...collected, "from"],
      { namespace: "handoff", name: "other" },
      result,
    );
    check(
      [...collected, "from"],
      { namespace: "other", name: "collected" },
      result,
    );
    check([...handoff, "workflowOutputs"], { decision: "collected" });
  });
});

describe("shared explicit Memory snapshot contract", () => {
  it.each(snapshot.cases)(
    "checks $name in a snapshot stage",
    ({ path, value, valid }) => {
      const draft = patchDraft(
        readDraft(snapshot.workflow),
        ["spec", "stages", "snapshot", ...path],
        value,
      );
      expect(
        buildGraph(draft).nodes.some((node) => node.type === "stage"),
      ).toBe(true);
      expect(validateDraft(draft).some((p) => p.severity === "error")).toBe(
        !valid,
      );
    },
  );
  it("displays the model-free snapshot Stage", () => {
    expect(
      buildGraph(readDraft(snapshot.workflow)).nodes.find(
        (node) => node.type === "stage",
      )?.subtitle,
    ).toContain("memory-snapshot@1");
  });
});

describe("document conflict transitions", () => {
  const branch = ["spec", "stages", "merge", "on", "conflict"];
  it("draws and renames a conflict handler", () => {
    const draft = patchDraft(
      readDraft(transforms["document-merge@2"]),
      branch,
      { next: "review" },
    );
    expect(
      buildGraph(draft).edges.some((edge) => edge.label === "conflict"),
    ).toBe(true);
    const renamed = renameBlock(draft, ["spec", "stages", "review"], "resolve");
    expect(at(renamed.value, branch)).toEqual({ next: "resolve" });
  });
  it.each([
    ["document-merge@2", { retry: { maxAttempts: 2, then: { fail: {} } } }],
    ["document-merge@2", { succeed: {} }],
    ["document-merge@2", { next: "missing" }],
  ] as const)("rejects an invalid conflict branch on %s", (ref, action) => {
    const draft = patchDraft(readDraft(transforms[ref]), branch, action);
    expect(
      validateDraft(draft).some(
        (problem) =>
          problem.severity === "error" && problem.path.includes("conflict"),
      ),
    ).toBe(true);
  });
});
