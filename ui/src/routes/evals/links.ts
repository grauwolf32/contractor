import type { EvalArtifact, EvalDataset } from "../../api/evals";
import { artifactDetailPath } from "../../app/artifact-path";

export function artifactHref(a: EvalArtifact): string {
  // The immutable report pair has a single reader for both formats.
  if (a.scope === "audit") return `/reports/${encodeURIComponent(a.scopeId)}`;
  return artifactDetailPath(
    a.scope === "user" ? { kind: "user" } : { kind: a.scope, id: a.scopeId },
    a,
  );
}

export function readerURL(meta: EvalDataset, caseId?: string) {
  const params = new URLSearchParams({
    project: meta.projectId,
    dataset: meta.datasetId,
    revision: meta.revision,
  });
  if (caseId) params.set("case", caseId);
  return "/evals/datasets?" + params;
}
