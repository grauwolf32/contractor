import type { Efficiency } from "../../api/evals";
import { formatUSDUnits, usdUnits } from "../../app/format";
import { duration } from "../../ui/analytics-helpers";

export type Totals = Efficiency["total"];
export const measures = {
  cost: "Cost / pass",
  pass: "Pass rate",
  time: "Duration",
  spend: "Spend",
};
export type Measure = keyof typeof measures;
export const keys = Object.keys(measures) as Measure[];
export const priced = (t: Totals) => t.priced === t.count;
export const rate = (n: number) =>
  n.toLocaleString("en-US", { maximumFractionDigits: 1 });
export function usable(t: Totals, k: Measure) {
  if (k === "cost") return priced(t) && !t.unresolved;
  if (k === "spend") return priced(t);
  return true;
}
export function value(t: Totals, k: Measure, arm: "a" | "b") {
  const v = t[arm];
  if (k === "pass") return (BigInt(v.passed) * 1000000n) / BigInt(t.count);
  if (k === "time")
    return v.medianMs === null ? null : BigInt(Math.round(v.medianMs * 1000));
  if (v.amount === null) return null;
  if (k === "cost") {
    if (!usable(t, k) || !v.passed) return null;
    return usdUnits(v.amount) / BigInt(v.passed);
  }
  return usdUnits(v.amount);
}
// Sub-cent costs are common in paired samples. Keep comparisons visible.
export function evalUSD(units: bigint) {
  if (units === 0n || units >= 10n ** 17n) return formatUSDUnits(units);
  if (units < 10n ** 14n) return "<$0.0001";
  return (
    "$0." + ((units + 5n * 10n ** 13n) / 10n ** 14n).toString().padStart(4, "0")
  );
}
export function display(t: Totals, k: Measure, arm: "a" | "b") {
  const v = value(t, k, arm);
  if (v === null) return "—";
  if (k === "pass") return rate((t[arm].passed * 100) / t.count) + "%";
  if (k === "time") return duration(t[arm].medianMs);
  return evalUSD(v);
}
export function barScale(suites: Totals[], k: Measure) {
  const max =
    k === "pass"
      ? 1000000
      : Math.max(
          1,
          ...suites.flatMap((t) => [
            Number(value(t, k, "a")),
            Number(value(t, k, "b")),
          ]),
        );
  return (t: Totals, arm: "a" | "b") =>
    (100 * Number(value(t, k, arm))) / max + "%";
}
export function priceDirection(t: Totals) {
  return (
    usdUnits(t.b.amount!) * BigInt(t.a.passed) -
    usdUnits(t.a.amount!) * BigInt(t.b.passed)
  );
}
export const outcomes = {
  both: "Both pass",
  lost: "Regression",
  gain: "Gain",
  miss: "Both fail",
  unresolved: "Unresolved",
};
export type Filter = keyof typeof outcomes | "all" | "gaps";
export type Select = (filter: Filter, suite?: string) => void;
