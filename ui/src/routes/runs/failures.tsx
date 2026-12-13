import type { FailureFilters } from "../../api/run-failures";
import { useQuery } from "@tanstack/react-query";
import { useRef } from "react";
import { useSearchParams } from "react-router";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { dashboardPolling } from "../../app/dashboard-polling";
import { getRunFailures, type FailureOverview } from "../../api/run-failures";
import { CursorControls } from "../../app/cursor-controls";
import { useURLCursorStack } from "../../app/pagination";
import { ContextLink } from "../../app/context-navigation";
import { ErrorNotice } from "../../app/error-notice";
import { RefreshButton } from "../../app/refresh-button";
import { compactId, formatNumber, formatUSD, plural } from "../../app/format";
import "./failures.css";

const reasons: Record<string, string> = {
  "~other": "Other causes",
  unknown: "Cause unavailable",
  worker_deadline_exceeded: "Worker timed out",
  worker_output_limit_exceeded: "Worker output limit exceeded",
  worker_budget_exhausted: "Worker budget exhausted",
  worker_compaction_failed: "Context compaction failed",
  worker_summarization_failed: "Summarization failed",
  planner_execution_failed: "Planning failed",
  worker_gateway_unavailable: "Worker gateway unavailable",
  gateway_unavailable: "Model service unavailable",
};
function label(code: string) {
  return Object.hasOwn(reasons, code)
    ? reasons[code]!
    : code.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
}
function rate(failed: number, succeeded: number) {
  return failed + succeeded ? (100 * failed) / (failed + succeeded) : null;
}
function comparison(data: FailureOverview, current: number | null) {
  const prior = rate(data.previousFailed, data.previousSucceeded);
  if (current === null || prior === null)
    return (
      <small>
        {current === null ? "No resolved runs" : "No prior results"}
      </small>
    );
  const delta = Number((current - prior).toFixed(1));
  return (
    <small className={delta > 0 ? "rf-bad" : delta < 0 ? "rf-good" : undefined}>
      {delta > 0 ? "+" : ""}
      {delta.toFixed(1)} pp vs prior {data.daily.length} days
    </small>
  );
}
type Spend = FailureOverview["spend"];
const basisLabels = {
  reported: "Reported",
  estimated: "Estimated",
  mixed: "Reported + estimated",
  none: "No priced calls",
};
function amountLabel(spend: Spend) {
  if (spend.amount === null) return "Cost unavailable";
  return [
    spend.amount + " USD",
    basisLabels[spend.basis],
    spend.partial ? spend.partial + " partial" : "",
    spend.unavailable ? spend.unavailable + " unavailable" : "",
  ]
    .filter(Boolean)
    .join(" · ");
}
function Metrics({ data }: { data: FailureOverview }) {
  const {
    failed,
    succeeded,
    cancelled,
    affectedProjects,
    projectCount,
    spend,
  } = data;
  const current = rate(failed, succeeded);
  const missing = spend.partial + spend.unavailable;
  return (
    <div className="rf-kpis">
      <div title="Failed divided by succeeded and failed runs">
        <b>Failure rate</b>
        <strong>{current === null ? "—" : current.toFixed(1) + "%"}</strong>
        {comparison(data, current)}
      </div>
      <div>
        <b>Failed runs</b>
        <strong>{formatNumber(failed)}</strong>
        <small>{formatNumber(succeeded)} succeeded</small>
      </div>
      <div title={"LLM cost · " + amountLabel(spend)}>
        <b>LLM cost of failures</b>
        <strong>{formatUSD(spend.amount)}</strong>
        <small className={missing ? "rf-warning" : undefined}>
          {!failed
            ? "No failed runs"
            : spend.amount === null
              ? "Cost unavailable"
              : missing
                ? [
                    spend.partial
                      ? formatNumber(spend.partial) + " partial"
                      : "",
                    spend.unavailable
                      ? formatNumber(spend.unavailable) + " unpriced"
                      : "",
                  ]
                    .filter(Boolean)
                    .join(" · ")
                : basisLabels[spend.basis]}
        </small>
      </div>
      <div>
        <b>Affected projects</b>
        <strong>{formatNumber(affectedProjects)}</strong>
        <small>of {formatNumber(projectCount)} with activity</small>
      </div>
      <div>
        <b>Cancelled</b>
        <strong>{formatNumber(cancelled)}</strong>
        <small>Excluded from failure rate</small>
      </div>
    </div>
  );
}

const utcDay = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC",
  day: "numeric",
  month: "short",
});
const utcTime = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC",
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
});
function Trend({ daily }: { daily: FailureOverview["daily"] }) {
  const max = Math.max(1, ...daily.map((d) => d.failed));
  return (
    <section className="rf-trend">
      <h3>
        Failed runs by day <small>UTC</small>
      </h3>
      <div className="rf-plot">
        {daily.map(({ day, failed }) => {
          const text = day + " · " + plural(failed, "failed run");
          return (
            <div key={day} role="img" aria-label={text} title={text}>
              <span style={{ height: (failed / max) * 80 + "%" }}>
                {(daily.length === 7 ||
                  (failed === max &&
                    daily.find((d) => d.failed === max)?.day === day)) && (
                  <b>{failed}</b>
                )}
              </span>
            </div>
          );
        })}
      </div>
      <div className="rf-dates">
        <small>{utcDay.format(new Date(daily[0]!.day))}</small>
        <small>{utcDay.format(new Date(daily.at(-1)!.day))}</small>
      </div>
    </section>
  );
}

function Breakdown({
  data,
  cause,
  pick,
}: {
  data: FailureOverview;
  cause: string;
  pick: (key: string, jump?: boolean) => void;
}) {
  const leader = data.causes[0];
  return (
    <>
      {leader && (
        <div className="rf-lead">
          <span>
            <strong>{label(leader.key)}</strong> · {leader.failed} of{" "}
            {plural(data.failed, "failure")}{" "}
            {leader.topProject && (
              <>
                {" "}
                · {leader.topProject.failed} in {leader.topProject.name}
              </>
            )}
            {leader.spend.amount !== null && (
              <> · {formatUSD(leader.spend.amount)} known LLM cost</>
            )}
          </span>
          <button onClick={() => pick(leader.key, true)}>
            {cause === leader.key ? "All failures" : "View runs"} →
          </button>
        </div>
      )}
      <div className="rf-cols">
        <section className="rf-reasons">
          <h3>
            Why runs failed <small>Runs · LLM cost</small>
          </h3>
          {!leader && <p>No failure causes to display.</p>}
          {data.causes.map((c) => (
            <button
              key={c.key}
              aria-pressed={c.key === cause}
              onClick={() => pick(c.key)}
              title={amountLabel(c.spend)}
            >
              <span>{label(c.key)}</span>
              <span className="rf-bar">
                <i
                  style={{
                    width:
                      (100 * c.failed) / Math.max(1, leader?.failed ?? 1) + "%",
                  }}
                />
              </span>
              <b>{formatNumber(c.failed)}</b>
              <span className="rf-price">
                {formatUSD(c.spend.amount)}
                {c.spend.amount !== null &&
                  c.spend.partial + c.spend.unavailable > 0 && (
                    <small>Partial</small>
                  )}
              </span>
              <span aria-hidden="true">›</span>
            </button>
          ))}
        </section>
        <Trend daily={data.daily} />
      </div>
    </>
  );
}

function RunRow({
  row,
  filters,
}: {
  filters: FailureFilters;
  row: FailureOverview["items"][number];
}) {
  return (
    <details>
      <summary className="rf-row">
        <span>
          <strong>{row.workflow}</strong>
          <small>{row.projectName || "Standalone Run"}</small>
        </span>
        <span>{label(row.code)}</span>
        <span className="rf-price">
          {formatUSD(row.amount)}
          {row.coverage === "partial" && <small>Partial</small>}
        </span>
        <time dateTime={row.finishedAt} title={row.finishedAt}>
          {utcTime.format(new Date(row.finishedAt))}
        </time>
        <code title={row.runId}>{compactId(row.runId)}</code>
      </summary>
      <div className="rf-extra">
        {row.stage && (
          <span>
            Last stage <code>{row.stage}</code>
          </span>
        )}
        <code>{row.code}</code>
        <span>
          {row.amount === null
            ? "Cost unavailable"
            : row.amount + " USD · " + basisLabels[row.basis]}
        </span>
        <ContextLink
          returnLabel="Failures"
          contextState={{
            runSource: {
              kind: "failures",
              label: "Failures",
              options: filters,
            },
          }}
          to={"/runs/" + encodeURIComponent(row.runId)}
        >
          Open Run →
        </ContextLink>
      </div>
    </details>
  );
}
export function RunFailuresPanel() {
  const api = usePublicAPI();
  const [params, setParams] = useSearchParams();
  const days = params.get("days") === "30" ? 30 : 7;
  const scope = params.get("scope") === "eval" ? "eval" : "project";
  const cause = params.get("cause") ?? "";
  const projectId = params.get("projectId") ?? "";
  const heading = useRef<HTMLHeadingElement>(null);
  const pages = useURLCursorStack({
    onChange: () => heading.current?.scrollIntoView?.({ block: "start" }),
  });
  const query = {
    days,
    scope,
    ...(cause ? { cause } : {}),
    ...(projectId ? { projectId } : {}),
    ...(pages.cursor ? { cursor: pages.cursor } : {}),
    limit: 25,
  } as const;
  const { data, error, isFetching, refetch, isPlaceholderData } = useQuery({
    queryKey: queryKeys.runs.failures(query),
    queryFn: ({ signal }) => getRunFailures(api, query, signal),
    ...dashboardPolling(pages.cursor),
    placeholderData: (previous, last) =>
      last?.queryKey[2] === scope &&
      last.queryKey[3] === days &&
      last.queryKey[4] === projectId
        ? previous
        : undefined,
    retry: false,
  });
  function update(key: string, value: string) {
    const next = new URLSearchParams(params);
    next.delete("cursor");
    next.delete("cause");
    if (key === "scope") next.delete("projectId");
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { preventScrollReset: true });
  }
  function pick(key: string, jump = false) {
    update("cause", key === cause ? "" : key);
    if (jump || window.innerWidth <= 820)
      heading.current?.scrollIntoView?.({ block: "start" });
  }
  const selected = data?.causes.find((c) => c.key === cause);
  const projectMissing =
    projectId && !data?.projects.some((p) => p.projectId === projectId);
  return (
    <section
      className="run-failures"
      aria-label="Failure analytics"
      aria-busy={isFetching}
    >
      <div className="rf-hl">
        <h2>Failure overview</h2>
        <select
          aria-label="Run scope"
          value={scope}
          onChange={(e) => update("scope", e.target.value)}
        >
          <option value="project">Projects</option>
          <option value="eval">Evals</option>
        </select>
        <select
          aria-label="Project"
          value={projectId}
          onChange={(e) => update("projectId", e.target.value)}
        >
          <option value="">All projects</option>
          {projectMissing && (
            <option value={projectId}>
              {data ? "No activity for project" : "Selected project"}
            </option>
          )}
          {data?.projects.map((p) => (
            <option key={p.projectId} value={p.projectId}>
              {p.name}
            </option>
          ))}
        </select>
        <select
          aria-label="Period"
          value={days}
          onChange={(e) => update("days", e.target.value)}
        >
          <option value="7">Last 7 days</option>
          <option value="30">Last 30 days</option>
        </select>
        <RefreshButton
          isFetching={isFetching}
          onRefresh={() => void refetch()}
        />
      </div>
      {error && (
        <ErrorNotice
          error={error}
          context="Could not load Run failures"
          onRetry={() => void refetch()}
        />
      )}
      {error && !data && (
        <button
          className="rf-clear"
          onClick={() => setParams({ view: "failures" })}
        >
          Reset filters
        </button>
      )}
      {!data && !error && <p role="status">Loading Run failures…</p>}
      {data && (
        <>
          {data.moreProjects && (
            <small>
              Project picker limited to 200 projects. Totals include all
              matching Runs.
            </small>
          )}
          <Metrics data={data} />
          <Breakdown data={data} cause={cause} pick={pick} />
          <div className="rf-hl">
            <h3 ref={heading}>
              {cause ? label(cause) : "All failed runs"}{" "}
              <small>{cause ? (selected?.failed ?? 0) : data.failed}</small>
            </h3>
            {cause && (
              <button className="rf-clear" onClick={() => update("cause", "")}>
                Clear cause ×
              </button>
            )}
          </div>
          {!isPlaceholderData && (
            <div className="rf-results">
              {data.items.length > 0 ? (
                <>
                  <div className="rf-row rf-heading">
                    <b>Workflow / Project</b>
                    <b>Primary cause</b>
                    <b>LLM cost</b>
                    <b>Finished · UTC</b>
                    <b>Run ID</b>
                  </div>
                  {data.items.map((row) => (
                    <RunRow key={row.runId} row={row} filters={query} />
                  ))}
                </>
              ) : (
                <p>
                  {data.failed
                    ? "No matching failures."
                    : "No failed runs in this period."}
                </p>
              )}
            </div>
          )}
          {isPlaceholderData ? (
            <p className="rf-wait" role="status">
              Loading runs…
            </p>
          ) : (
            <CursorControls
              label="Failed runs"
              {...pages.controls(data.page)}
              {...(pages.cursor ? { onFirst: pages.reset } : {})}
            />
          )}
          {data.failed > 0 && (
            <small>
              Each retained Run counts once by finish date in UTC. Known LLM
              cost includes all attempts of failed Runs.{" "}
              {amountLabel(data.spend)}
            </small>
          )}
        </>
      )}
    </section>
  );
}
