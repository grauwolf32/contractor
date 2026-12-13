import { hashKey } from "@tanstack/react-query";
import type { EvalExperiment, listEvalExperiments } from "../../api/evals";
export type ExperimentRow = Awaited<
  ReturnType<typeof listEvalExperiments>
>["items"][number];
export function finished(e: ExperimentRow) {
  return e.state === "finished" && e.freshness === "current";
}

// Portable experiments without a pinned dataset are only comparable internally.
export function cohort(e: EvalExperiment) {
  const s = e.setup;
  if (!s?.dataset || !s.caseIds?.length || !s.repetitions || s.source)
    return null;
  const { gates, requiredEqual, allowedDifferences } = s.comparison;
  return hashKey([
    e.projectId,
    e.controlMode,
    e.executionKind,
    s.dataset,
    [...s.caseIds].sort(),
    s.repetitions,
    s.checks,
    s.budgets,
    gates,
    requiredEqual,
    allowedDifferences,
  ]);
}

export function candidates(anchor: EvalExperiment, rows: ExperimentRow[]) {
  const dataset = anchor.setup?.dataset;
  if (!dataset || !cohort(anchor)) return [];
  return rows
    .filter(
      (r) =>
        finished(r) &&
        r.experimentId !== anchor.experimentId &&
        r.projectId === anchor.projectId &&
        r.datasetId === dataset.id &&
        r.executionKind === anchor.executionKind &&
        r.controlMode === anchor.controlMode &&
        r.expectedMembers === anchor.expectedMembers,
    )
    .slice(0, 7);
}
