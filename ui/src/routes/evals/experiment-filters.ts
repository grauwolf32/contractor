import { finished, type ExperimentRow } from "./comparison-group";
// The summary projection orders by the frozen comparison (baseline first).
export function rates(item: ExperimentRow) {
  const arms = item.variants?.map(
    (v) => item.summary?.quality[v.id]?.endToEndPass,
  );
  const [a, b] = arms ?? [];
  if (
    !finished(item) ||
    a?.value == null ||
    b?.value == null ||
    !a.denominator ||
    a.denominator !== b.denominator ||
    a.denominator * 2 !== item.expectedMembers ||
    item.summary?.completeQualityPairs !== a.denominator
  )
    return;
  return {
    pass: (b.numerator * 100) / b.denominator,
    diff: ((b.numerator - a.numerator) * 100) / b.denominator,
  };
}
export function filterExperiments(
  items: ExperimentRow[],
  search: string,
  outcome: string,
) {
  const key = search.trim().toLowerCase();
  return items.filter((item) => {
    if (
      key &&
      ![
        item.name,
        item.datasetId,
        item.experimentId,
        ...(item.variants ?? []).map((v) => v.selector),
      ].some((x) => x?.toLowerCase().includes(key))
    )
      return false;
    switch (outcome) {
      case "Finished":
        return item.state === "finished";
      case "More passes":
        return (rates(item)?.diff ?? 0) > 0;
      case "Fewer passes":
        return (rates(item)?.diff ?? 0) < 0;
      case "In progress":
        return !["finished", "cancelled", "draft"].includes(item.state);
      default:
        return true;
    }
  });
}
