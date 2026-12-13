import { useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import { usePublicAPI } from "../../api/context";
import {
  type CrossProjectCheck,
  useProjectsIndex,
} from "../../api/cross-project";
import {
  loadReportAvailability,
  reportAvailabilityKey,
} from "../../api/report-availability";
import { Dialog, DialogHeader } from "../../app/dialog";
import { useDocumentTitle } from "../../app/document-title";
import { formatUSD, formatShortDateTime, plural } from "../../app/format";
import { Icon, type IconName } from "../../app/icon";
import { RecordedTime } from "../../app/recorded-time";
import { checkStateLabel } from "../../app/vocabulary";
import { auditProfileLabel } from "../../modules/checks/labels";
import { checkPath } from "../../modules/checks/links";
import { Button, ButtonLink, StatusChip } from "../../ui";
import { Brief } from "../../widgets/check-outcome/view";
import { costBasis } from "../../widgets/llm-cost/basis";
import { projectPath } from "./project-sections";
import {
  type Activity,
  type Row,
  type Scope,
  type Order,
  labels,
  projectRows,
  sortedRows,
  totals,
  usePortfolioPrices,
} from "./portfolio-data";
import "./portfolio.css";

const ROWS = 12;
function count(n: number, partial: boolean) {
  return partial ? (n ? n + "+" : "Unknown") : String(n);
}
function ResultCard({ check }: { check: CrossProjectCheck }) {
  const { audit, project } = check;
  const api = usePublicAPI();
  const report = useQuery({
    queryKey: reportAvailabilityKey(audit.auditId, audit.revision),
    queryFn: ({ signal }) => loadReportAvailability(api, audit.auditId, signal),
    staleTime: Infinity,
    retry: false,
  });
  const ready = report.data?.status === "ready";
  return (
    <Link
      className="pf-report"
      to={
        ready
          ? "/reports/" + encodeURIComponent(audit.auditId)
          : checkPath(project.projectId, audit.auditId)
      }
    >
      <span className="pf-report-top">
        <span className="pf-document">
          <Icon name="reports" size={17} />
        </span>
        <RecordedTime value={audit.finishedAt ?? audit.updatedAt} />
        <Icon name="arrow-right" size={15} />
      </span>
      <strong>{auditProfileLabel(audit)}</strong>
      <small>{project.name}</small>
      <span className="pf-foot">
        {ready ? (
          <span className="pf-ready">
            <Icon name="check" size={13} />
            Report ready
          </span>
        ) : report.isPending ? (
          "Checking report…"
        ) : report.data?.status === "pending" ? (
          "Report pending"
        ) : report.isError ? (
          "Report status unknown"
        ) : (
          "View check"
        )}
      </span>
    </Link>
  );
}
function Price({ row }: { row: Row }) {
  const value = row.cost;
  if (value?.amount == null)
    return <span className="pf-cost pf-muted">{row.missing}</span>;
  const hint = [
    row.stale ? "Last known" : "",
    value.pending || value.coverage === "pending" ? "Pending" : "",
    value.coverage === "partial" || value.historicalGap ? "Partial" : "",
    value.basis === "reported" ? "" : costBasis[value.basis],
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <span
      className="pf-cost"
      title={"USD " + value.amount + " · " + costBasis[value.basis]}
    >
      {formatUSD(value.amount)}
      {hint && <small>{hint}</small>}
    </span>
  );
}
function ProjectLine({ row, activity }: { row: Row; activity: Activity }) {
  const { project, waiting, oldest, latest, paused } = row;
  const status = latest ? checkStateLabel(latest.state) : undefined;
  const extraPaused = paused - (latest?.state === "paused" ? 1 : 0);
  return (
    <Link className="pf-row" to={projectPath(project.projectId)}>
      <span className="pf-project">
        <Icon name="projects" size={16} />
        <span>
          <strong>{project.name}</strong>
          {oldest && (
            <small title="Creation date of the oldest recorded item awaiting review">
              {activity.issuesIncomplete ? "Oldest loaded" : "Oldest"} ·{" "}
              <RecordedTime value={oldest} />
            </small>
          )}
        </span>
      </span>
      <span className="pf-number">
        {waiting ? (
          <StatusChip size="sm" tone="review" glyph={false}>
            {count(waiting, activity.issuesIncomplete)}
            <span className="pf-mobile"> to review</span>
          </StatusChip>
        ) : (
          <span className="pf-muted">
            {count(0, activity.issuesIncomplete)}
            <span className="pf-mobile"> to review</span>
          </span>
        )}
      </span>
      <span className="pf-cell">
        {status && latest ? (
          <>
            <StatusChip size="sm" tone={status.tone}>
              {status.label}
            </StatusChip>
            <small>
              <RecordedTime value={latest.updatedAt} />
            </small>
          </>
        ) : (
          <small>{activity.checksIncomplete ? "Unknown" : "No checks"}</small>
        )}
        {extraPaused > 0 && (
          <small className="pf-paused">
            + {count(extraPaused, activity.checksIncomplete)} paused
          </small>
        )}
      </span>
      <Price row={row} />
      <Icon name="chevron-right" size={15} />
    </Link>
  );
}

export function ProjectPortfolio({
  activity,
  onNewProject,
}: {
  activity: Activity;
  onNewProject: () => void;
}) {
  useDocumentTitle("Projects");
  const index = useProjectsIndex();
  const [scope, setScope] = useState<Scope>("attention");
  const [order, setOrder] = useState<Order>("review");
  const [limit, setLimit] = useState(ROWS);
  const [brief, setBrief] = useState("");
  const title = useId(),
    copyId = useId();
  const reads = usePortfolioPrices(index.projects);
  const rows = projectRows(index.projects, activity, reads.prices);
  const incomplete = index.partial || index.truncated;
  const summary = totals(rows, incomplete);
  const projects = (n: number, isPartial: boolean) =>
    isPartial ? count(n, true) + " projects" : plural(n, "project", "projects");
  const affected = (n: number, partial: boolean) =>
    partial && n === 0
      ? "Activity incomplete"
      : "Across " + projects(n, partial);
  const waiting = count(summary.waiting, activity.issuesIncomplete);
  const paused = count(summary.paused, activity.checksIncomplete);
  const reports = activity.checks
    .filter(({ audit }) => audit.state === "completed")
    .sort(
      (a, b) =>
        Date.parse(b.audit.finishedAt ?? b.audit.updatedAt) -
        Date.parse(a.audit.finishedAt ?? a.audit.updatedAt),
    )
    .slice(0, 3);
  const visible = sortedRows(rows, scope, order);
  const loading = index.isPending || !activity.settled;
  function choose(value: Scope) {
    setLimit(ROWS);
    setScope(value);
    setOrder(
      value === "spend" ? "cost" : value === "paused" ? "recent" : "review",
    );
  }
  function openBrief() {
    const lines = sortedRows(rows, "attention", "review");
    setBrief(
      [
        projects(rows.length, incomplete) +
          " · " +
          waiting +
          " awaiting review · " +
          paused +
          " paused checks",
        ...(activity.incomplete
          ? ["Activity is incomplete. Counts cover only loaded records."]
          : []),
        ...lines
          .slice(0, 5)
          .map((r) =>
            [
              r.project.name,
              r.waiting
                ? count(r.waiting, activity.issuesIncomplete) + " to review"
                : "",
              r.oldest
                ? "oldest recorded " + formatShortDateTime(r.oldest)
                : "",
              r.paused
                ? count(r.paused, activity.checksIncomplete) + " paused"
                : "",
            ]
              .filter(Boolean)
              .join(" · "),
          ),
        ...(lines.length > 5
          ? ["And " + (lines.length - 5) + " more projects."]
          : []),
        "All-time LLM spend · " + summary.amount + " · " + summary.caption,
      ].join("\n"),
    );
  }
  function metric(
    value: Scope,
    icon: IconName,
    tone: string,
    heading: string,
    number: string,
    caption: string,
  ) {
    return (
      <button
        type="button"
        className="pf-stat"
        aria-pressed={scope === value}
        onClick={() => choose(scope === value ? "attention" : value)}
      >
        <span className="pf-stat-label">
          <span className={"pf-mark " + tone}>
            <Icon name={icon} size={17} />
          </span>
          {heading}
        </span>
        <b>{number}</b>
        <span>{caption}</span>
      </button>
    );
  }
  return (
    <div className="pf">
      <div className="pf-content">
        <header className="pf-top">
          <div>
            <h1>Portfolio overview</h1>
            <p>
              {loading
                ? "Loading projects and activity…"
                : incomplete
                  ? "Across loaded projects"
                  : "Across all active projects"}
            </p>
          </div>
          {!loading && rows.length > 0 && (
            <Button
              size="sm"
              icon={<Icon name="reports" size={15} />}
              onClick={openBrief}
            >
              Team brief
            </Button>
          )}
        </header>
        {loading ? null : !rows.length ? (
          incomplete ? (
            <div className="pf-warning">
              Project inventory unavailable.{" "}
              <Button size="sm" onClick={() => void index.refetch()}>
                Retry
              </Button>
            </div>
          ) : (
            <div className="pf-empty">
              <span className="pf-mark blue">
                <Icon name="projects" />
              </span>
              <h2>Create your first project</h2>
              <p>Keep checks, materials and results together in one place.</p>
              <Button
                variant="primary"
                icon={<Icon name="plus" />}
                onClick={onNewProject}
              >
                New project
              </Button>
            </div>
          )
        ) : (
          <>
            {activity.incomplete && (
              <div className="pf-warning">
                Some activity is missing. Counts and dates cover loaded records
                only.
                <Button size="sm" onClick={() => void index.refetch()}>
                  Retry
                </Button>
              </div>
            )}
            <div
              className="pf-stats"
              role="group"
              aria-label="Portfolio filters"
            >
              {metric(
                "all",
                "projects",
                "blue",
                "Projects",
                count(rows.length, incomplete),
                activity.checksIncomplete
                  ? count(summary.running, true) + " running"
                  : plural(summary.running, "check", "checks") + " running",
              )}
              {metric(
                "review",
                "issues",
                "amber",
                "Awaiting review",
                waiting,
                affected(summary.waitingProjects, activity.issuesIncomplete),
              )}
              {metric(
                "paused",
                "pause",
                "rose",
                "Paused checks",
                paused,
                affected(summary.pausedProjects, activity.checksIncomplete),
              )}
              {metric(
                "spend",
                "coins",
                "green",
                "LLM spend",
                reads.fetching && summary.amount === "—" ? "…" : summary.amount,
                summary.caption,
              )}
            </div>
            {(reads.more > 0 || reads.errors > 0) && (
              <div className="pf-prices">
                <span>
                  LLM cost · {reads.prices.size} of{" "}
                  {count(rows.length, incomplete)} projects checked.
                  {reads.errors > 0
                    ? " Some prices could not be refreshed."
                    : ""}
                </span>
                {reads.errors > 0 && (
                  <Button
                    size="xs"
                    disabled={reads.fetching}
                    onClick={reads.retry}
                  >
                    Retry prices
                  </Button>
                )}
                {reads.more > 0 && (
                  <Button
                    size="xs"
                    disabled={reads.fetching}
                    onClick={reads.load}
                  >
                    Load {reads.more} more
                  </Button>
                )}
              </div>
            )}
            <section className="pf-table-block">
              <header className="pf-heading">
                <h2>
                  {labels[scope]}{" "}
                  <span>
                    {count(
                      visible.length,
                      scope === "all" || scope === "spend"
                        ? incomplete
                        : activity.incomplete,
                    )}
                  </span>
                </h2>
                <div className="pf-tools">
                  <button
                    type="button"
                    className="pf-link"
                    onClick={() =>
                      choose(scope === "attention" ? "all" : "attention")
                    }
                  >
                    {scope === "attention" ? "All projects" : "Needs attention"}
                  </button>
                  <select
                    aria-label="Sort projects"
                    value={order}
                    onChange={(event) => {
                      setOrder(event.target.value as Order);
                      setLimit(ROWS);
                    }}
                  >
                    <option value="review">Most to review</option>
                    <option value="oldest">Oldest waiting</option>
                    <option value="recent">Last updated</option>
                    <option value="cost">Highest spend</option>
                    <option value="name">Name A–Z</option>
                  </select>
                </div>
              </header>
              {visible.length ? (
                <div className="pf-grid">
                  <div className="pf-row pf-columns">
                    <span>Project</span>
                    <span>To review</span>
                    <span>Latest check</span>
                    <span>LLM spend</span>
                    <span />
                  </div>
                  {visible.slice(0, limit).map((row) => (
                    <ProjectLine
                      key={row.project.projectId}
                      row={row}
                      activity={activity}
                    />
                  ))}
                </div>
              ) : (
                <p className="pf-clear">
                  {activity.incomplete
                    ? "No matches in loaded activity."
                    : scope === "paused"
                      ? "No paused checks."
                      : scope === "review"
                        ? "No issues awaiting review."
                        : "No pending decisions or paused checks."}
                </p>
              )}
              {visible.length > limit && (
                <Button size="sm" onClick={() => setLimit((n) => n + ROWS)}>
                  Show more projects
                </Button>
              )}
            </section>
            <section className="pf-results">
              <header className="pf-heading">
                <h2>Recent results</h2>
                <Link className="pf-link" to="/reports">
                  All reports <Icon name="arrow-right" size={14} />
                </Link>
              </header>
              {reports.length ? (
                <div>
                  {reports.map((check) => (
                    <ResultCard check={check} key={check.audit.auditId} />
                  ))}
                </div>
              ) : (
                <p>
                  {activity.checksIncomplete
                    ? "No completed checks in the loaded activity."
                    : "Completed checks will appear here."}
                </p>
              )}
            </section>
          </>
        )}
        <div className="pf-tools">
          <ButtonLink size="sm" to="/checks/new">
            Start a check
          </ButtonLink>
        </div>
        {brief && (
          <Dialog
            className="ui-dialog ui-panel pf-dialog"
            labelledBy={title}
            onRequestClose={() => setBrief("")}
            dismissOnBackdrop
          >
            <DialogHeader
              id={title}
              title="Team brief"
              close={{ label: "Close brief", onClose: () => setBrief("") }}
            />
            <Brief text={brief} id={copyId} />
          </Dialog>
        )}
      </div>
    </div>
  );
}
