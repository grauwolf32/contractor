import type { EvalSeries, listEvalExperiments } from "../../api/evals";
import { compactId } from "../../app/format";

export type ExperimentRow = Awaited<
  ReturnType<typeof listEvalExperiments>
>["items"][number];
export function finished(e: ExperimentRow) {
  return e.state === "finished" && e.freshness === "current";
}

export function datasetLabel(dataset: NonNullable<EvalSeries["dataset"]>) {
  return dataset.id + " · " + compactId(dataset.revision);
}
