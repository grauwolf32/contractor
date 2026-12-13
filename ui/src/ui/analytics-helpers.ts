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
