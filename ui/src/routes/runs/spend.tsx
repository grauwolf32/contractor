import { period } from "../../ui/analytics-helpers";
import { analyticsScope } from "./analytics-params";
import { ScopeBreakdown } from "./analytics-scope";
import { useQuery } from "@tanstack/react-query";
import { useRef } from "react";
import { useSearchParams } from "react-router";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { dashboardPolling } from "../../app/dashboard-polling";
import { getRunSpend, type SpendFilters } from "../../api/run-spend";
import { CursorControls } from "../../app/cursor-controls";
import { ErrorNotice } from "../../app/error-notice";
import { useURLCursorStack } from "../../app/pagination";
import { RefreshButton } from "../../app/refresh-button";
import { PromptCachePanel } from "../../widgets/llm-cost/prompt-cache";
import { SpendCharts } from "./spend-chart";
import { type Drill, nf } from "./spend-format";
import { Icon } from "../../app/icon";
import { SpendSummary } from "./spend-summary";
import { parseSpendView } from "./spend-view";
import { SpendTable } from "./spend-table";
import { AnalyticsControls } from "../../ui/analytics-controls";

export function RunSpendPanel() {
  const api = usePublicAPI();
  const [params, setParams] = useSearchParams();
  const scope = analyticsScope(params);
  const days = params.get("days") === "30" ? 30 : 7;
  const projectId = params.get("projectId") ?? "";
  const view = parseSpendView(params);
  const overview = useRef<HTMLElement>(null);
  const breakdown = useRef<HTMLElement>(null);
  function jump() {
    breakdown.current?.focus({ preventScroll: true });
    breakdown.current?.scrollIntoView?.({ block: "start" });
  }
  const pages = useURLCursorStack({ onChange: jump });
  const query: SpendFilters = {
    scope,
    days,
    ...view,
    ...(projectId ? { projectId } : {}),
    ...(pages.cursor ? { cursor: pages.cursor } : {}),
    limit: 25,
  };
  const { data, error, refetch, isFetching, isPlaceholderData } = useQuery({
    queryKey: queryKeys.runs.spend(query),
    queryFn: ({ signal }) => getRunSpend(api, query, signal),
    ...dashboardPolling(pages.cursor),
    placeholderData: (previous, last) =>
      last?.queryKey[2] === scope &&
      last.queryKey[3] === days &&
      last.queryKey[4] === projectId
        ? previous
        : undefined,
    retry: false,
  });
  function update(changes: Record<string, string>) {
    const next = new URLSearchParams(params);
    next.delete("cursor");
    for (const [key, value] of Object.entries(changes)) {
      if (value) next.set(key, value);
      else next.delete(key);
    }
    setParams(next, { preventScrollReset: true });
  }
  function filter(key: string, value: string) {
    update({
      facet: "",
      value: "",
      ...(key === "scope" ? { projectId: "" } : {}),
      [key]: value,
    });
  }
  const drill: Drill = (facet, value) => {
    update({ group: "run", order: "", facet: facet ?? "", value: value ?? "" });
    jump();
  };
  function change(group: SpendFilters["group"], order: SpendFilters["order"]) {
    update({
      group,
      order,
      ...(group !== "run" ? { facet: "", value: "" } : {}),
    });
  }
  const blank = data?.current.count === 0;
  return (
    <section
      id="analytics"
      ref={overview}
      aria-label="Spend analytics"
      aria-busy={isFetching}
    >
      <div className="spend-title">
        <h2>
          LLM spend{" "}
          <RefreshButton
            size="sm"
            isFetching={isFetching}
            {...(pages.cursor ? { label: "Resume live" } : {})}
            onRefresh={() => (pages.cursor ? update({}) : void refetch())}
          />
        </h2>
        <AnalyticsControls {...{ scope, projectId, days, filter, data }} />
      </div>
      {error && (
        <>
          <ErrorNotice
            error={error}
            context="Could not load Run spend"
            onRetry={() => void refetch()}
          />
          <button className="go" onClick={() => setParams({ view: "spend" })}>
            Reset filters
          </button>
        </>
      )}
      {!data && !error && <p role="status">Loading Run spend…</p>}
      {data && (
        <>
          <ScopeBreakdown split={data.byScope} />
          {data.moreProjects && (
            <small>
              The picker shows up to 200 projects. Totals include all matching
              runs.
            </small>
          )}
          {!blank && <SpendSummary data={data} drill={drill} />}
          {blank || data.current.amount === null ? (
            <section className="panel blank">
              <Icon name={blank ? "calendar" : "coins"} size={28} />
              <h3>{blank ? "No finished runs" : "No recorded cost"}</h3>
              <p>
                {blank
                  ? period(data.asOf ?? data.daily[days - 1]!.day, days)
                  : "None of the " +
                    nf(data.current.count) +
                    " runs have a known price."}
              </p>
              {projectId ? (
                <button className="go" onClick={() => filter("projectId", "")}>
                  Show all projects <Icon name="arrow-right" />
                </button>
              ) : (
                days === 7 && (
                  <button className="go" onClick={() => filter("days", "30")}>
                    Show last 30 days <Icon name="arrow-right" />
                  </button>
                )
              )}
            </section>
          ) : (
            <SpendCharts
              data={data}
              drill={drill}
              selectedDay={view.facet === "day" ? view.value : undefined}
            />
          )}
          {!blank && (
            <PromptCachePanel
              value={data.promptCache}
              onModels={() => {
                if (query.group !== "model") change("model", "spend");
                jump();
              }}
            />
          )}
          {!blank && (
            <section
              className="panel breakdown"
              aria-label="Spend breakdown"
              tabIndex={-1}
              ref={breakdown}
            >
              <SpendTable
                data={data}
                drill={drill}
                query={query}
                change={change}
                loading={isPlaceholderData}
                top={() =>
                  overview.current?.scrollIntoView?.({ block: "start" })
                }
              />
              {!isPlaceholderData && (
                <CursorControls
                  label="Spend pages"
                  {...pages.controls(data.page)}
                  {...(pages.cursor ? { onFirst: pages.reset } : {})}
                />
              )}
            </section>
          )}
          <div className="method">
            Finished runs · Last {days} UTC days · USD
          </div>
        </>
      )}
    </section>
  );
}
