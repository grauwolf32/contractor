import { candidates, cohort } from "./comparison-group";
import { describe, it, expect } from "vitest";
import { createEvalFixture } from "../../test/evals-fixture";
import { rank, measure, type Ranked } from "./ranking";
import { rates } from "./experiment-filters";

function experiment() {
  const e = createEvalFixture({ prepared: true }).state.experiment;
  e.state = "finished";
  e.freshness = "current";
  return e;
}
function row(name: string, passed: number, amount: string | null): Ranked {
  const arm = { amount, passed, variantId: name, medianMs: null };
  return {
    arm: "b",
    key: name,
    color: 0,
    pair: {
      name,
      id: name,
      a: "reference",
      b: name,
      snapshot: "view-1",
      total: {
        count: 10,
        suiteId: "",
        priced: amount === null ? 0 : 10,
        timed: 0,
        reported: true,
        estimated: false,
        a: { ...arm, variantId: "a" },
        b: arm,
        both: passed,
        lost: 0,
        gain: 0,
        miss: 10 - passed,
        unresolved: 0,
        gaps: 0,
      },
    },
  };
}
describe("Eval ranking", () => {
  it("binds a cohort to a workspace, exact cases, rubric and immutable revision", () => {
    const a = experiment(),
      b = experiment();
    expect(cohort(a)).not.toBeNull();
    b.setup!.caseIds!.reverse();
    expect(cohort(a)).toBe(cohort(b));
    b.setup!.dataset!.revision = "different";
    expect(cohort(b)).not.toBe(cohort(a));
    const c = experiment();
    c.setup!.repetitions = 3;
    expect(cohort(c)).not.toBe(cohort(a));
    const d = experiment();
    d.setup!.caseIds = ["unrelated"];
    expect(cohort(d)).not.toBe(cohort(a));
    expect(cohort({ ...a, projectId: "unrelated" })).not.toBe(cohort(a));
    const f = experiment();
    delete f.setup!.dataset;
    expect(cohort(f)).toBeNull();
  });
  it("limits peers and rejects stale or unrelated summaries", () => {
    const a = experiment(),
      other = { ...a, datasetId: a.setup!.dataset!.id, experimentId: "other" };
    expect(
      candidates(a, [
        { ...other, projectId: "other" },
        { ...other, freshness: "stale" },
        other,
      ]),
    ).toEqual([other]);
    expect(
      candidates(
        a,
        Array.from({ length: 50 }, (_, i) => ({
          ...other,
          experimentId: String(i),
        })),
      ),
    ).toHaveLength(7);
  });
  it("keeps zero, partial, missing prices and no passes distinct", () => {
    const free = row("free", 3, "0"),
      missing = row("none", 10, null),
      partial = row("part", 9, "1"),
      paid = row("paid", 8, "2"),
      zero = row("zero", 0, "1");
    partial.pair.total.priced = 9;
    const rows = [missing, partial, paid, zero, free];
    expect(rank(rows, "cost", 0).slice(0, 2)).toEqual([free, paid]);
    expect(rank(rows, "pass", 85)).toEqual([missing, partial]);
    expect(measure(zero, "cost")).toBeNull();
    expect(measure(partial, "spend")).toBeNull();
    expect(measure(free, "cost")).toBe(0n);
    expect(measure(paid, "time")).toBeNull();
  });
  it("counts pass differences only on complete paired summaries", () => {
    const e = experiment();
    const item = { ...e, variants: e.setup!.variants };
    item.summary!.completeQualityPairs = 4;
    expect(rates(item)).toEqual({ pass: 50, diff: -25 });
    item.summary!.completeQualityPairs = 3;
    expect(rates(item)).toBeUndefined();
    expect(rates({ ...item, freshness: "stale" })).toBeUndefined();
  });
});
