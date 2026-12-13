export function loadedCount(n: number, partial: boolean) {
  return partial ? (n ? n + "+" : "—") : String(n);
}

export interface Segment {
  label: string;
  count: number;
  color: string;
}

/** Upper bounds are exclusive. Unusable timestamps remain in the denominator. */
export function timeBuckets(
  values: number[],
  bands: readonly [number, string][],
): Segment[] {
  const colors = ["success", "info", "warning", "danger"];
  const ranges = bands.map(([end, label], i) => ({
    label,
    end,
    color: colors[i] ?? "muted",
    count: 0,
  }));
  let unknown = 0;
  for (const value of values) {
    const range = ranges.find((r) => value >= 0 && value < r.end);
    if (range) range.count++;
    else unknown++;
  }
  if (unknown)
    ranges.push({
      label: "Unknown",
      end: Infinity,
      color: "muted",
      count: unknown,
    });
  return ranges;
}
