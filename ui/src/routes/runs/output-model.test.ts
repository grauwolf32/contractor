import { describe, expect, it } from "vitest";
import cases from "../../../../api/testdata/project-material.json";
import { conformsTo } from "../../api/contract";

import type { WorkflowResource } from "../../api/workflows";
import {
  missingOutputCopy,
  organizeRunOutputs,
  parseWorkflowIdentity,
  requireWorkflowOutputs,
} from "./output-model";

const declarations: WorkflowResource["outputs"] = {
  report: {
    required: true,
    mediaTypes: ["text/markdown"],
    primary: true,
  },
  diagram: {
    required: false,
    mediaTypes: ["text/vnd.likec4"],
    primary: true,
  },
  trace: { required: false, mediaTypes: ["application/json"] },
};

describe("Run output presentation model", () => {
  it.each(cases)(
    "validates project material declarations · $name",
    (example) => {
      const schema =
        example.location === "input"
          ? "ArtifactSlot"
          : example.location === "result"
            ? "StageResultArtifactSlot"
            : "WorkflowOutputArtifactSlot";
      const slot = {
        required: true,
        mediaTypes: ["application/json"],
        ...example.fields,
      };
      expect(conformsTo(schema, slot)).toBe(example.valid);
      if (example.location !== "output") return;
      const workflow = {
        ref: { name: "check", version: "1" },
        entryStage: "review",
        mcpRequirements: {
          required: false,
          totalConsumers: 0,
          consumers: [],
          truncated: false,
        },
        parameters: {},
        inputs: {},
        stages: {},
        outputs: { report: slot },
      } as WorkflowResource;
      const read = () => requireWorkflowOutputs(workflow, workflow.ref);
      if (!example.valid) {
        expect(read).toThrow("invalid Workflow contract");
        return;
      }
      const [entry] = organizeRunOutputs({}, read());
      expect(entry?.declaration?.projectMaterial === true).toBe(
        example.eligible,
      );
      expect(entry?.kind === "primary").toBe(slot.primary === true);
    },
  );

  it("orders present primary results before missing and supporting outputs", () => {
    const entries = organizeRunOutputs(
      {
        report: {
          namespace: "outputs",
          name: "report",
          revision: "report-r1",
        },
        legacy: {
          namespace: "outputs",
          name: "legacy",
          revision: "legacy-r1",
        },
        trace: {
          namespace: "outputs",
          name: "trace",
          revision: "trace-r1",
        },
      },
      declarations,
    );

    expect(entries.map(({ slot, kind }) => [slot, kind])).toEqual([
      ["report", "primary"],
      ["diagram", "primary"],
      ["trace", "declared"],
      ["legacy", "unclassified"],
    ]);
    expect(entries[1]?.artifact).toBeUndefined();
  });

  it("never promotes present outputs when the exact contract is unavailable", () => {
    expect(
      organizeRunOutputs({
        report: {
          namespace: "outputs",
          name: "report",
          revision: "report-r1",
        },
      }),
    ).toMatchObject([{ slot: "report", kind: "unclassified" }]);
  });

  it("validates exact Workflow identity and distinguishes pending from missing", () => {
    const identity = parseWorkflowIdentity("review-source@2026.09");
    expect(identity).toEqual({ name: "review-source", version: "2026.09" });
    expect(parseWorkflowIdentity("review-source@latest@1")).toBeUndefined();

    const workflow = {
      ref: { name: "review-source", version: "2026.09" },
      entryStage: "review",
      mcpRequirements: {
        required: false,
        totalConsumers: 0,
        consumers: [],
        truncated: false,
      },
      parameters: {},
      inputs: {},
      outputs: declarations,
      stages: {},
    } satisfies WorkflowResource;
    expect(requireWorkflowOutputs(workflow, identity!)).toBe(declarations);
    expect(() =>
      requireWorkflowOutputs(workflow, {
        name: "review-source",
        version: "older",
      }),
    ).toThrow("invalid Workflow contract");
    expect(missingOutputCopy(declarations.report!, "running")).toContain(
      "not available yet",
    );
    expect(missingOutputCopy(declarations.report!, "succeeded")).toContain(
      "missing",
    );
  });
});
