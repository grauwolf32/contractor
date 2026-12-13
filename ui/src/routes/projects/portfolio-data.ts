import { useQueries } from "@tanstack/react-query";
import { pollInterval } from "../../app/polling";
import { CROSS_PROJECT_LIMITS } from "../../api/cross-project";
import { useState } from "react";
import { usePublicAPI } from "../../api/context";
import { getLLMCost, type LLMCost } from "../../api/llm-cost";
import { queryKeys } from "../../api/query-keys";
import type { Project } from "../../api/projects";
import { formatUSDUnits, usdUnits } from "../../app/format";
import { costBasis } from "../../widgets/llm-cost/basis";
import type { useProjectActivity } from "./project-activity";

export type Activity = ReturnType<typeof useProjectActivity>;
export type Order = "review" | "name" | "recent" | "cost" | "oldest";
export const labels = {
  attention: "Needs attention",
  all: "All projects",
  review: "Awaiting review",
  paused: "Paused checks",
  spend: "LLM spend",
};
export type Scope = keyof typeof labels;
const BATCH = 8;
export function usePortfolioPrices(projects: readonly Project[]) {
  const api = usePublicAPI();
  const [limit, setLimit] = useState(BATCH);
  // Only a user action expands the priced window. Filtering and sorting never change it.
  const window = projects.slice(0, limit);
  const queries = useQueries({
    queries: window.map(({ projectId }) => ({
      queryKey: queryKeys.llmCost("project", projectId),
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        getLLMCost(api, "project", projectId, signal),
      staleTime: CROSS_PROJECT_LIMITS.pollMs,
      refetchInterval: pollInterval<LLMCost>({
        interval: CROSS_PROJECT_LIMITS.pollMs,
        settled: (value) => !value.pending && value.coverage !== "pending",
        // A later run can change a settled price. This costs one read per
        // loaded project, so recheck less often than single-query dashboards.
        settledInterval: 5 * 60_000,
        maxInterval: 15 * 60_000,
      }),
      refetchIntervalInBackground: false,
      refetchOnWindowFocus: false,
      retry: false,
    })),
  });
  const prices = new Map(
    window.map(({ projectId }, index) => [projectId, queries[index]!]),
  );
  const errors = queries.filter((q) => q.isError);
  const fetching = queries.some((q) => q.isFetching);
  return {
    prices,
    fetching,
    errors: errors.length,
    more: Math.min(BATCH, projects.length - window.length),
    load: () => setLimit((n) => n + BATCH),
    retry: () => {
      for (const q of errors.slice(0, BATCH)) void q.refetch();
    },
  };
}

type Prices = ReturnType<typeof usePortfolioPrices>["prices"];
export function projectRows(
  projects: readonly Project[],
  activity: Activity,
  prices: Prices,
) {
  return projects.map((project) => {
    const data = activity.byProject.get(project.projectId);
    const price = prices.get(project.projectId);
    const cost = price?.data;
    return {
      project,
      latest: data?.latest,
      paused: data?.states.paused ?? 0,
      running: data?.states.active ?? 0,
      waiting: data?.possibleIssues.count ?? 0,
      oldest: data?.possibleIssues.oldest,
      cost,
      units: cost?.amount == null ? null : usdUnits(cost.amount),
      stale: price?.isError === true,
      missing: !price
        ? "Not loaded"
        : price.isPending
          ? "Loading…"
          : price.isError
            ? "Unavailable"
            : cost?.pending || cost?.coverage === "pending"
              ? "Pending"
              : "No price data",
    };
  });
}
export type Row = ReturnType<typeof projectRows>[number];

export function totals(rows: Row[], incomplete: boolean) {
  let amount = 0n,
    priced = 0,
    partial = incomplete,
    pending = false,
    waiting = 0,
    paused = 0,
    waitingProjects = 0,
    pausedProjects = 0,
    running = 0;
  const sources = new Set<LLMCost["basis"]>();
  for (const row of rows) {
    waiting += row.waiting;
    paused += row.paused;
    running += row.running;
    if (row.waiting) waitingProjects++;
    if (row.paused) pausedProjects++;
    if (row.cost?.pending || row.cost?.coverage === "pending") pending = true;
    if (
      row.stale ||
      row.cost?.coverage !== "complete" ||
      row.cost.historicalGap
    )
      partial = true;
    if (row.units === null) continue;
    priced++;
    amount += row.units;
    sources.add(row.cost!.basis);
  }
  const basis = sources.size > 1 ? "mixed" : ([...sources][0] ?? "none");
  const caption = [
    partial && priced ? "Partial" : "",
    pending ? "Updating" : !priced ? "No recorded cost" : "",
    priced ? costBasis[basis] : "",
    partial || !priced
      ? priced + " of " + rows.length + (incomplete ? "+" : "")
      : "All time",
  ]
    .filter(Boolean)
    .join(" · ");
  return {
    waiting,
    paused,
    waitingProjects,
    pausedProjects,
    running,
    caption,
    amount: priced ? formatUSDUnits(amount) : pending ? "Pending" : "—",
  };
}

export function sortedRows(rows: Row[], scope: Scope, sort: Order) {
  return rows
    .filter((r) =>
      scope === "attention"
        ? r.waiting || r.paused
        : scope === "review"
          ? r.waiting
          : scope === "paused"
            ? r.paused
            : true,
    )
    .sort((a, b) => {
      const time = (row: Row) =>
        Date.parse(row.latest?.updatedAt ?? row.project.updatedAt);
      const oldest = (row: Row) =>
        row.oldest ? Date.parse(row.oldest) : Infinity;
      if (sort === "cost" && a.units !== b.units)
        return a.units === null
          ? 1
          : b.units === null || a.units > b.units
            ? -1
            : 1;
      if (sort === "name") return a.project.name.localeCompare(b.project.name);
      if (sort === "oldest")
        return oldest(a) - oldest(b) || b.waiting - a.waiting;
      if (sort === "review")
        return (
          b.waiting - a.waiting ||
          oldest(a) - oldest(b) ||
          b.paused - a.paused ||
          time(b) - time(a)
        );
      return time(b) - time(a);
    });
}
