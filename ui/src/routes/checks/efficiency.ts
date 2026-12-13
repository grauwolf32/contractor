import { formatUSDUnits, usdUnits } from "../../app/format";
import type { Efficiency, EfficiencyQuery } from "../../api/review-analytics";
type Totals = Efficiency["current"];
export type Row = Efficiency["items"][number];
export type Drill = (
  facet?: EfficiencyQuery["facet"],
  value?: string,
  order?: EfficiencyQuery["order"],
) => void;
export const complete = (t: Totals) => t.unavailable + t.partial === 0;
export const pending = (t: Totals) => t.review + t.evidence;
export function average(t: Totals, divisor: number) {
  if (!complete(t) || !divisor || t.amount === null) return "—";
  const units = usdUnits(t.amount);
  const per = (units + BigInt(Math.floor(divisor / 2))) / BigInt(divisor);
  return formatUSDUnits(per === 0n && units > 0n ? 1n : per);
}
export function change(a: Totals, b: Totals, mean = false) {
  if (!complete(a) || !complete(b) || a.amount === null || b.amount === null)
    return null;
  const current = usdUnits(a.amount) * BigInt(mean ? b.checks : 1);
  const prior = usdUnits(b.amount) * BigInt(mean ? a.checks : 1);
  if (!prior) return null;
  const diff = current - prior;
  return (
    Number((diff * 1000n + (diff < 0 ? -1n : 1n) * (prior / 2n)) / prior) / 10
  );
}
