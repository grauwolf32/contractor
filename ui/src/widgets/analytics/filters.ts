import { useRef } from "react";
import { useSearchParams } from "react-router";
import { useURLCursorStack } from "../../app/pagination";
import { jumpTo } from "../../ui/analytics-helpers";

export function useDashboardFilters() {
  const [params, setParams] = useSearchParams();
  const overview = useRef<HTMLElement>(null),
    table = useRef<HTMLElement>(null);
  const jump = () => jumpTo(table.current);
  const pages = useURLCursorStack({ onChange: jump });
  const days: 7 | 30 = params.get("days") === "30" ? 30 : 7,
    projectId = params.get("projectId") ?? "";
  const common = {
    days,
    limit: 10,
    ...(projectId ? { projectId } : {}),
    ...(pages.cursor ? { cursor: pages.cursor } : {}),
  };
  function update(changes: Record<string, string>, scroll = false) {
    const next = new URLSearchParams(params);
    next.delete("cursor");
    for (const [k, v] of Object.entries(changes))
      if (v) next.set(k, v);
      else next.delete(k);
    setParams(next, { preventScrollReset: true });
    if (scroll) jump();
  }
  function filter(k: string, v: string) {
    update({ group: "", facet: "", value: "", order: "", [k]: v });
  }
  const placeholderData = <T>(
    prev: T | undefined,
    last: { queryKey: readonly unknown[] } | undefined,
  ) =>
    last?.queryKey[3] === days && last.queryKey[4] === projectId
      ? prev
      : undefined;
  return {
    common,
    params,
    pages,
    overview,
    table,
    days,
    projectId,
    filter,
    update,
    placeholderData,
  };
}
export type Filters = ReturnType<typeof useDashboardFilters>;
export const dateLabel = (iso: string, offset = 0) => {
  const d = new Date(iso);
  d.setUTCDate(d.getUTCDate() + offset);
  return d.toLocaleDateString("en-GB", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
};
export const period = (iso: string, days: number) =>
  dateLabel(iso, -days) + " – " + dateLabel(iso, -1) + " UTC";
export function elapsed(seconds: number | undefined) {
  if (seconds === undefined || seconds < 0) return "—";
  const m = Math.floor(seconds / 60),
    h = Math.floor(m / 60);
  if (h >= 24) return Math.floor(h / 24) + "d " + (h % 24) + "h";
  if (h) return h + "h " + (m % 60) + "m";
  return m ? m + "m" : Math.floor(seconds) + "s";
}
export const percent = (n: number, d: number) =>
  d ? ((n * 100) / d).toFixed(1) + "%" : "—";

// Allocate leftover tenths by largest remainder so the visible legend sums to 100%.
export function shares(
  values: (number | bigint)[],
  denominator?: number | bigint,
) {
  const parts = values.map((v) => BigInt(v));
  const sum = parts.reduce((n, x) => n + x, 0n);
  const total = denominator === undefined ? sum : BigInt(denominator);
  if (!total) return values.map(() => "—");
  const units = parts.map((v) => Number((1000n * v) / total));
  if (sum === total) {
    const count = 1000 - units.reduce((n, v) => n + v, 0);
    const order = parts
      .map((v, i) => ({ i, r: (1000n * v) % total }))
      .sort((a, b) => (a.r === b.r ? 0 : a.r > b.r ? -1 : 1));
    for (const { i } of order.slice(0, count)) units[i] = units[i]! + 1;
  } else {
    // Top groups use the full denominator even when the tail isn't plotted.
    parts.forEach((v, i) => {
      units[i] = Number((1000n * v + total / 2n) / total);
    });
  }
  return units.map((v) => (v / 10).toFixed(1) + "%");
}
