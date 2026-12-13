import { cohort, type ExperimentRow } from "./comparison-group";
import type { PublicAPI } from "../../api/client";
import {
  getEvalExperiment,
  listEvalEfficiency,
  type EvalExperiment,
} from "../../api/evals";
import { type Totals, type Measure, usable, value } from "./efficiency-data";
type Pair = {
  id: string;
  name: string;
  snapshot: string;
  a: string;
  b: string;
  total: Totals;
};
export type Ranked = { pair: Pair; arm: "a" | "b"; key: string; color: number };

async function pair(
  api: PublicAPI,
  e: EvalExperiment,
  signal: AbortSignal,
): Promise<Pair | null> {
  if (
    e.state !== "finished" ||
    e.freshness !== "current" ||
    !e.viewSnapshot ||
    e.deletionRequestedAt
  )
    return null;
  const { total, viewSnapshot, freshness } = await listEvalEfficiency(
    api,
    e.experimentId,
    { limit: 1, viewSnapshot: e.viewSnapshot, filter: "all" },
    signal,
  );
  if (
    !total.count ||
    total.unresolved ||
    viewSnapshot !== e.viewSnapshot ||
    freshness !== "current"
  )
    return null;
  const label = (arm: "a" | "b") =>
    e.setup?.variants.find((v) => v.id === total[arm].variantId)?.selector ??
    total[arm].variantId;
  return {
    id: e.experimentId,
    name: e.name,
    snapshot: viewSnapshot,
    a: label("a"),
    b: label("b"),
    total,
  };
}

export async function buildBoard(
  api: PublicAPI,
  anchor: EvalExperiment,
  peers: ExperimentRow[],
  signal: AbortSignal,
) {
  const first = await pair(api, anchor, signal);
  if (!first) return { rows: [], skipped: 0 };
  const context = cohort(anchor);
  const matches: Pair[] = [first];
  let skipped = 0;
  // Bound parallel reads. A missing peer must not hide a usable base pair.
  for (let i = 0; i < peers.length; i += 2) {
    signal.throwIfAborted();
    const chunk = await Promise.allSettled(
      peers.slice(i, i + 2).map(async (row) => {
        const other = await getEvalExperiment(api, row.experimentId, signal);
        if (context === null || cohort(other) !== context) return null;
        return pair(api, other, signal);
      }),
    );
    signal.throwIfAborted();
    for (const entry of chunk) {
      if (entry.status === "rejected") {
        skipped++;
        continue;
      }
      if (entry.value?.total.count === first.total.count)
        matches.push(entry.value);
    }
  }
  const rows = matches.flatMap((p, index) =>
    (["a", "b"] as const).map((arm, j) => ({
      pair: p,
      arm,
      key: p.id + ":" + arm,
      color: index * 2 + j,
    })),
  );
  return { rows, skipped };
}

export function measure(r: Ranked, k: Measure) {
  return usable(r.pair.total, k) ? value(r.pair.total, k, r.arm) : null;
}
export function rank(rows: Ranked[], sort: Measure, min: number) {
  return rows
    .filter((r) => r.pair.total[r.arm].passed * 100 >= min * r.pair.total.count)
    .sort((a, b) => {
      const x = measure(a, sort),
        y = measure(b, sort);
      if (x === y) return 0;
      if (x === null) return 1;
      if (y === null) return -1;
      return (x < y ? -1 : 1) * (sort === "pass" ? -1 : 1);
    });
}
