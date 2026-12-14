import { expect, it } from "vitest";

import result from "../../../../api/testdata/evals/valid/result-audit.json" with { type: "json" };
import type { EvalArtifact } from "../../api/evals";
import { artifactHref } from "./links";

it("opens both the result and its citation in the owning Audit report", () => {
  for (const ref of [result.outputs.report, result.evidence[0]!.artifact]) {
    expect(artifactHref(ref as EvalArtifact)).toBe(
      `/reports/${result.execution.ref.id}`,
    );
  }
});
