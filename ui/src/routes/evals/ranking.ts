import type { EvalEntry } from "../../api/evals";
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

// Keep the linked experiment first even after newer series members arrive.
export function boardRows(entries: EvalEntry[], anchor: string): Ranked[] {
  const resolved = entries.filter(
    (item) => item.total.count > 0 && item.total.unresolved === 0,
  );
  resolved.sort(
    (a, b) =>
      Number(b.experimentId === anchor) - Number(a.experimentId === anchor),
  );
  return resolved.flatMap(
    (
      { experimentId: id, name, viewSnapshot: snapshot, a, b, total },
      index,
    ) => {
      const pair = { id, name, snapshot, a, b, total };
      return (["a", "b"] as const).map((arm, j) => ({
        pair,
        arm,
        key: id + ":" + arm,
        color: index * 2 + j,
      }));
    },
  );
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
