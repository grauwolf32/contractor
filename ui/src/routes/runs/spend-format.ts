import type { Spend, SpendFilters } from "../../api/run-spend";
import { formatUSDUnits, usdUnits } from "../../app/format";

type Totals = Spend["current"];
export type Drill = (facet?: SpendFilters["facet"], value?: string) => void;
export type Analytics = { data: Spend; drill: Drill };
export const units = (amount: string | null) => usdUnits(amount ?? "0");
export const full = (t: Totals) => t.count - t.partial - t.unavailable;
export const complete = (t: Totals) => full(t) === t.count;
export const comparable = (data: Pick<Spend, "current" | "previous">) =>
  complete(data.current) && complete(data.previous);
export const tone = (v: bigint) => (v > 0n ? "up" : v < 0n ? "down" : "");
export const sign = (v: bigint) => (v > 0n ? "+" : v < 0n ? "−" : "");
export const delta = (v: bigint) => sign(v) + formatUSDUnits(v < 0n ? -v : v);
export const nf = (n: number | bigint) => n.toLocaleString("en-US");
export const pct = (n: bigint, d: bigint) => {
  if (!d) return "—";
  const tenths = (1000n * n + d / 2n) / d;
  return nf(tenths / 10n) + "." + (tenths % 10n).toString() + "%";
};
export const width = (n: bigint, d: bigint) =>
  d ? Number((n * 1000000n) / d) / 10000 : 0;
export function average(t: Totals, model = false) {
  const count = model ? BigInt(t.pricedCalls) : BigInt(full(t));
  return count ? units(model ? t.amount : t.completeAmount) / count : null;
}
export const money = (v: bigint | null) =>
  v === null ? "—" : v === 0n ? "$0.00" : formatUSDUnits(v);
export function dateLabel(iso: string, offset = 0) {
  const d = new Date(iso);
  d.setUTCDate(d.getUTCDate() + offset);
  return d.toLocaleDateString("en-GB", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}
export function capital(s: string) {
  return s.charAt(0).toUpperCase() + s.slice(1);
}
