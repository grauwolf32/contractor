import { formatElapsed } from "../app/format";

export function duration(ms: number | null) {
  if (ms === null) return "—";
  if (ms === 0) return "0s";
  return formatElapsed(ms < 1000 ? ms : Math.round(ms / 1000) * 1000).replace(
    / 0[sm]$/,
    "",
  );
}
export function jumpTo(el: HTMLElement | null) {
  el?.focus({ preventScroll: true });
  el?.scrollIntoView?.({ block: "start" });
}

export const dateLabel = (iso: string, offset = 0) => {
  const d = new Date(iso);
  d.setUTCDate(d.getUTCDate() + offset);
  return d.toLocaleDateString("en-GB", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
};
// Older Run responses only have the final calendar date, without a cutoff.
export function period(end: string, days: number, previous = false) {
  const offset = previous ? -days : 0;
  const time = end.includes("T")
    ? " · " + new Date(end).toISOString().slice(11, 19)
    : "";
  return (
    dateLabel(end, offset + 1 - days) +
    " – " +
    dateLabel(end, offset) +
    time +
    " UTC"
  );
}

export const pct = (n: bigint, d: bigint) => {
  if (!d) return "—";
  const tenths = (1000n * n + d / 2n) / d;
  return (
    (tenths / 10n).toLocaleString("en-US") +
    "." +
    (tenths % 10n).toString() +
    "%"
  );
};
export const width = (n: bigint, d: bigint) =>
  d ? Number((n * 1000000n) / d) / 10000 : 0;
