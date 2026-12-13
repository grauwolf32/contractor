import type { SpendFilters } from "../../api/run-spend";
type Group = SpendFilters["group"];
type Order = SpendFilters["order"];
export const groups = ["project", "workflow", "model", "run"] as const;
export function parseSpendView(params: URLSearchParams) {
  const group = groups.find((g) => g === params.get("group")) ?? "project";
  const order =
    sortOptions(group, true).find(([o]) => o === params.get("order"))?.[0] ??
    "spend";
  const facet = (
    [
      "project",
      "workflow",
      "model",
      "day",
      "source",
      "state",
      "coverage",
    ] as const
  ).find((f) => params.get("facet") === f);
  const value = params.get("value");
  return {
    group,
    order,
    ...(group === "run" && facet && value ? { facet, value } : {}),
  };
}
export function sortOptions(group: Group, compare: boolean) {
  const choices: [Order, string][] = [["spend", "Highest spend"]];
  if (group === "run") choices.push(["latest", "Latest first"]);
  else {
    if (group !== "model" && compare)
      choices.push(["change", "Largest increase"]);
    choices.push(
      ["count", "Most runs"],
      ["average", group === "model" ? "Cost per call" : "Cost per run"],
    );
  }
  return choices;
}
