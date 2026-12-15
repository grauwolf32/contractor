import { analyticsScope } from "./analytics-params";
import { ScopeBreakdown } from "./analytics-scope";
import { duration, jumpTo, period } from "../../ui/analytics-helpers";
import { useQuery } from "@tanstack/react-query";
import { useSearchParams } from "react-router";
import { useRef, useState } from "react";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { dashboardPolling } from "../../app/dashboard-polling";
import {
  getRunPerformance,
  type Performance,
  type PerformanceFilters,
} from "../../api/run-performance";
import { Icon } from "../../app/icon";
import { ContextLink } from "../../app/context-navigation";
import { formatTimestamp, formatShortDateTime } from "../../app/format";
import { RefreshButton } from "../../app/refresh-button";
import { CursorControls } from "../../app/cursor-controls";
import { ErrorNotice } from "../../app/error-notice";
import { useURLCursorStack } from "../../app/pagination";
import { Cell, Stat, Difference } from "../../ui/analytics";
import { AnalyticsControls } from "../../ui/analytics-controls";
import {
  TimingSummary,
  PerformanceCharts,
  SplitBar,
  type TimingDrill,
} from "./performance-charts";
import { nf, capital } from "./spend-format";

type Row = Performance["items"][number];
function Run({ row, query }: { row: Row; query: PerformanceFilters }) {
  const [open, setOpen] = useState(false);
  const r = row.run;
  if (!r) return null;
  const created = Date.parse(r.createdAt),
    start = Date.parse(r.startedAt ?? ""),
    finish = Date.parse(r.finishedAt);
  const valid = start >= created && start <= finish;
  return (
    <>
      <button
        className="data-row runitem"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <span className="rname">
          <b>{row.name}</b>
          <small>{formatShortDateTime(r.finishedAt)}</small>
        </span>
        <Cell label="Outcome">
          <span className={"tag " + r.state}>
            <i />
            {capital(r.state)}
          </span>
        </Cell>
        <Cell label="Before start">
          {duration(valid ? start - created : null)}
        </Cell>
        <Cell label="After start">
          {duration(valid ? finish - start : null)}
        </Cell>
        <Cell label="Elapsed">
          <b>{duration(finish >= created ? finish - created : null)}</b>
        </Cell>
        <Icon name="chevron-right" size={14} />
      </button>
      {open && (
        <dl className="run-reader">
          <Stat label="Run ID">
            <ContextLink
              returnLabel="Performance"
              contextState={{
                runSource: {
                  kind: "performance",
                  label: "Performance",
                  options: query,
                },
              }}
              to={"/runs/" + encodeURIComponent(row.key)}
            >
              {row.key} →
            </ContextLink>
          </Stat>
          <Stat label="Project">{r.projectName}</Stat>
          <Stat label="Created">{formatTimestamp(r.createdAt)}</Stat>
          <Stat label="First start">
            {r.startedAt ? formatTimestamp(r.startedAt) : "—"}
          </Stat>
          <Stat label="Finished">{formatTimestamp(r.finishedAt)}</Stat>
          {!valid && (
            <Stat label="Excluded">Missing or inconsistent timestamps</Stat>
          )}
        </dl>
      )}
    </>
  );
}
const groups = ["workflow", "project", "run"] as const;
const labels = {
  elapsed: "Avg. elapsed",
  p90: "P90 elapsed",
  count: "Run count",
  change: "Slowdown",
  before: "Before start",
  after: "After start",
};
const facets = ["day", "timing", "project", "workflow"] as const;
export function RunPerformancePanel() {
  const api = usePublicAPI();
  const [params, setParams] = useSearchParams();
  const overview = useRef<HTMLElement>(null),
    table = useRef<HTMLElement>(null);
  const jump = () => jumpTo(table.current);
  const pages = useURLCursorStack({ onChange: jump });
  const scope = analyticsScope(params),
    days = params.get("days") === "30" ? 30 : 7,
    projectId = params.get("projectId") ?? "";
  const group = groups.find((g) => g === params.get("group")) ?? "workflow";
  const runs = group === "run";
  const sorts = runs
    ? (["elapsed", "before", "after"] as const)
    : (["elapsed", "p90", "change", "count"] as const);
  const order = sorts.find((k) => k === params.get("order")) ?? "elapsed";
  const facet = runs
      ? facets.find((f) => params.get("facet") === f)
      : undefined,
    value = params.get("value");
  const query: PerformanceFilters = {
    scope,
    days,
    group,
    order,
    limit: 25,
    ...(projectId ? { projectId } : {}),
    ...(facet && value ? { facet, value } : {}),
    ...(pages.cursor ? { cursor: pages.cursor } : {}),
  };
  const { data, error, refetch, isFetching, isPlaceholderData } = useQuery({
    queryKey: queryKeys.runs.performance(query),
    queryFn: ({ signal }) => getRunPerformance(api, query, signal),
    ...dashboardPolling(pages.cursor),
    retry: false,
    placeholderData: (prev, last) =>
      last?.queryKey[2] === scope &&
      last.queryKey[3] === days &&
      last.queryKey[4] === projectId
        ? prev
        : undefined,
  });
  function update(changes: Record<string, string>) {
    const next = new URLSearchParams(params);
    next.delete("cursor");
    for (const [k, v] of Object.entries(changes))
      if (v) next.set(k, v);
      else next.delete(k);
    setParams(next, { preventScrollReset: true });
  }
  function filter(k: string, v: string) {
    update({
      facet: "",
      value: "",
      ...(k === "scope" ? { projectId: "" } : {}),
      [k]: v,
    });
  }
  const drill: TimingDrill = (facet, v, sort) => {
    update({ group: "run", order: sort ?? "", facet: facet ?? "", value: v });
    jump();
  };
  const max = Math.max(
    ...(data?.items.map((r) => r.current?.elapsedMs ?? 0) ?? []),
  );
  const caption =
    facet === "timing"
      ? value === "missing"
        ? "Missing times"
        : "P90 and above"
      : facet === "project"
        ? value === "~standalone"
          ? "Standalone"
          : (data?.projects.find((p) => p.projectId === value)?.name ?? value)
        : value;
  return (
    <section
      id="analytics"
      className="timing"
      aria-label="Performance analytics"
      ref={overview}
      aria-busy={isFetching}
      tabIndex={-1}
    >
      <div className="spend-title">
        <h2>
          Run duration{" "}
          <RefreshButton
            size="sm"
            isFetching={isFetching}
            {...(pages.cursor ? { label: "Resume live" } : {})}
            onRefresh={() => (pages.cursor ? update({}) : void refetch())}
          />
        </h2>
        <AnalyticsControls {...{ scope, days, projectId, data, filter }} />
      </div>
      {error && (
        <>
          <ErrorNotice
            context="Could not load Run performance"
            error={error}
            onRetry={() => void refetch()}
          />
          <button
            className="go"
            onClick={() => setParams({ view: "performance" })}
          >
            Reset filters
          </button>
        </>
      )}
      {!data && !error && <p role="status">Loading Run performance…</p>}
      {data && (
        <>
          <ScopeBreakdown split={data.byScope} />
          {data.moreProjects && (
            <small>
              The picker shows up to 200 projects. Totals include all matching
              runs.
            </small>
          )}
          {data.current.count === 0 ? (
            <section className="panel blank">
              <Icon name="calendar" size={28} />
              <h3>No finished runs</h3>
              <p>{period(data.asOf ?? data.daily[days - 1]!.day, days)}</p>
              {projectId ? (
                <button className="go" onClick={() => filter("projectId", "")}>
                  Show all projects
                </button>
              ) : (
                days === 7 && (
                  <button className="go" onClick={() => filter("days", "30")}>
                    Show last 30 days
                  </button>
                )
              )}
            </section>
          ) : (
            <>
              <TimingSummary {...{ data, drill }} />
              <PerformanceCharts {...{ data, drill }} />
              <section
                id="breakdown"
                ref={table}
                className="panel breakdown"
                aria-label="Time breakdown"
                tabIndex={-1}
              >
                <div className="tabletitle">
                  <h3>Time breakdown</h3>
                  <div
                    role="group"
                    aria-label="Group by"
                    className="tabs ui-filter-chips"
                  >
                    {groups.map((k) => (
                      <button
                        key={k}
                        aria-pressed={group === k}
                        onClick={() =>
                          update({ group: k, order: "", facet: "", value: "" })
                        }
                      >
                        {capital(k)}s
                      </button>
                    ))}
                  </div>
                  <label className="picker">
                    <Icon name="sort" size={15} />
                    <select
                      aria-label="Sort by"
                      value={order}
                      onChange={(e) => update({ order: e.target.value })}
                    >
                      {sorts.map((k) => (
                        <option key={k} value={k}>
                          {runs && k === "elapsed"
                            ? "Longest first"
                            : labels[k]}
                        </option>
                      ))}
                    </select>
                    <Icon name="chevron-down" size={14} />
                  </label>
                </div>
                {isPlaceholderData ? (
                  <p className="no-rows" role="status">
                    Loading breakdown…
                  </p>
                ) : (
                  <>
                    {runs && (
                      <div className="selection">
                        {facet && (
                          <button
                            className="chip"
                            onClick={() => update({ facet: "", value: "" })}
                          >
                            {caption}
                            <Icon name="close" size={13} />
                          </button>
                        )}
                        <span>{nf(data.selected)} runs</span>
                        <button
                          className="go"
                          onClick={() => jumpTo(overview.current)}
                        >
                          <Icon name="chevron-up" size={13} />
                          Overview
                        </button>
                      </div>
                    )}
                    <div
                      className={"columnhead " + (runs ? "runitem" : "perfrow")}
                    >
                      {(runs
                        ? [
                            "Run",
                            "Outcome",
                            "Before start",
                            "After start",
                            "Elapsed",
                            "",
                          ]
                        : [
                            capital(group),
                            data.current.timed === data.current.count
                              ? "Runs"
                              : "Timed / all",
                            "Avg. elapsed",
                            "P90",
                            "Change",
                            "Time split",
                            "",
                          ]
                      ).map((h) => (
                        <span key={h}>{h}</span>
                      ))}
                    </div>
                    {data.items.map((row) => {
                      if (runs)
                        return <Run key={row.key} {...{ row, query }} />;
                      const a = row.current;
                      if (!a || !row.previous) return null;
                      return (
                        <button
                          key={row.key}
                          className="data-row perfrow"
                          onClick={() => drill(group, row.key)}
                        >
                          <span className="gname">
                            <i className="ic">
                              <Icon
                                name={
                                  group === "workflow" ? "workflow" : "projects"
                                }
                                size={15}
                              />
                            </i>
                            {row.name}
                          </span>
                          <Cell label="Runs">
                            {a.timed === a.count
                              ? nf(a.count)
                              : nf(a.timed) + "/" + nf(a.count)}
                          </Cell>
                          <Cell label="Avg.">
                            <b>{duration(a.elapsedMs)}</b>
                          </Cell>
                          <Cell label="P90">{duration(a.p90Ms)}</Cell>
                          <Cell label="Change">
                            <Difference
                              current={a.elapsedMs}
                              previous={row.previous.elapsedMs}
                            />
                          </Cell>
                          <SplitBar value={a} max={max} />
                          <Icon name="chevron-right" size={14} />
                        </button>
                      );
                    })}
                    {!data.items.length && (
                      <p className="no-rows">No matching runs</p>
                    )}
                    <CursorControls
                      label="Performance pages"
                      {...pages.controls(data.page)}
                      {...(pages.cursor ? { onFirst: pages.reset } : {})}
                    />
                  </>
                )}
              </section>
              <div className="method">
                Elapsed time includes waits. Select a day or workflow to inspect
                individual runs.
              </div>
            </>
          )}
        </>
      )}
    </section>
  );
}
