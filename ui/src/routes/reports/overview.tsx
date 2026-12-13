import { useRef, useState } from "react";
import { Link } from "react-router";
import { Icon } from "../../app/icon";
import { Button } from "../../ui";
import { BriefButton } from "./brief";
import { reportPath, type ReportFilters, type ViewProps } from "./filters";
import { useReportStart } from "./reading-position";
import { useProjections } from "./projections";
import { Mark, Numbers, Ratings } from "./ratings";
import {
  categories,
  count,
  dateOf,
  narrative,
  notice,
  plural,
  rank,
  totals,
  type Category,
  type Totals,
} from "./summary";

const colors = ["blue", "violet", "mint", "amber", "rose", "teal"];
function projectColor(id: string) {
  let hash = 0;
  for (const ch of id) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
  return colors[hash % colors.length]!;
}
export function Overview({
  filters,
  reports,
  period,
  project,
  change,
}: ViewProps & { period: string; project: string | null }) {
  const { rows, retry } = useProjections(
    reports.isPending || reports.error ? [] : reports.reports,
  );
  const { page } = reports;
  const [expanded, expand] = useState(false);
  const results = useRef<HTMLDivElement>(null);
  const body = useReportStart();
  const metric =
    categories.find((c) => c.id === filters.metric) ?? categories[0]!;
  const ready = metric.id === "all";
  const groups = rank(rows);
  const t = totals(rows);
  const paged = page.count > 1;
  const pageLabel = paged
    ? " · Check page " + (page.index + 1) + " of " + page.count
    : "";
  const scope = (project ?? "All projects") + " · " + period + pageLabel;
  const partial = reports.partial || reports.truncated;
  const warning = partial
    ? "Some reports are unavailable. Totals cover only the listed reports."
    : "";
  const match = (s: Totals) => ready || s[metric.id] > 0;
  const sourceRows = rows.map((row) => ({ row, total: totals([row]) }));
  const rowsView = sourceRows.filter((x) => match(x.total));
  const projectView = groups.filter((group) => match(group.total));
  switch (filters.sort) {
    case "gaps":
      projectView.sort((a, b) => b.total.gaps - a.total.gaps);
      break;
    case "confirmed":
      projectView.sort((a, b) => b.total.confirmed - a.total.confirmed);
      break;
    case "latest":
      projectView.sort(
        (a, b) => Date.parse(b.list[0]!.date) - Date.parse(a.list[0]!.date),
      );
      break;
    case "name":
      projectView.sort((a, b) => a.title.localeCompare(b.title));
      break;
  }
  function labelFor(key: Category) {
    if (key === "all")
      return project
        ? "Latest · " + dateOf(rows[0]!)
        : "Across " + plural(t.projects, "project");
    if (t.loading) return "Loading…";
    if (key === "gaps" ? t.gapsUnknown : t.incomplete) return "Partial data";
    if (key === "confirmed") return t.high + " High or Critical";
    const n = (project ? sourceRows : groups).filter(
      (x) => x.total[key] > 0,
    ).length;
    if (!n) return key === "gaps" ? "No gaps reported" : "No pending decisions";
    return (
      (key === "pending" ? "Issues in " : "In ") +
      plural(n, project ? "report" : "project")
    );
  }
  return (
    <div ref={body} className="rp-body rp-overview">
      <header className="rp-flex rp-head">
        <div>
          <button
            className="rp-text rp-mobile"
            onClick={() => change({}, true)}
          >
            <Icon name="list" size={16} />
            Report list
          </button>
          <h1>{project ?? "Reports overview"}</h1>
          <div className="rp-scope">
            {project && (
              <button
                className="rp-text"
                onClick={() => change({ project: null })}
              >
                <Icon name="arrow-left" size={14} />
                All projects
              </button>
            )}
            {project ? period + pageLabel : scope}
          </div>
        </div>
        <div className="rp-acts">
          <select
            aria-label="Period"
            value={filters.days ?? ""}
            onChange={(e) =>
              change({
                days:
                  e.target.value === "7"
                    ? 7
                    : e.target.value === "30"
                      ? 30
                      : null,
              })
            }
          >
            <option value="">All dates</option>
            <option value="7">Last 7 days</option>
            <option value="30">Last 30 days</option>
          </select>
          <BriefButton reports={rows} scope={scope} warning={warning} />
        </div>
      </header>
      {warning && (
        <aside role="status" className="rp-warn">
          <span>{warning}</span>
          <Button size="xs" onClick={() => void reports.refetch()}>
            Refresh reports
          </Button>
        </aside>
      )}
      {reports.error ? (
        <div className="rp-empty">
          <h2>Report overview unavailable</h2>
          <Button size="sm" onClick={() => void reports.refetch()}>
            Retry overview
          </Button>
        </div>
      ) : reports.isPending ? (
        <p className="rp-none" role="status">
          Loading report availability…
        </p>
      ) : !rows.length ? (
        <div className="rp-empty">
          <Mark icon="reports" tone="blue" />
          <h2>
            {partial
              ? "Report list incomplete"
              : paged
                ? "No ready reports on this page"
                : filters.days
                  ? "No reports in this period"
                  : "No ready reports"}
          </h2>
          <p>
            {paged
              ? "Choose another page of checks."
              : "Completed reports will appear here when they are ready."}
          </p>
          {filters.days && (
            <button className="rp-btn" onClick={() => change({ days: null })}>
              Show all dates
            </button>
          )}
          {!project && !paged && !filters.days && !partial && (
            <Link className="rp-mobile" to="/checks">
              Open checks
            </Link>
          )}
        </div>
      ) : (
        <>
          {notice(t) && (
            <aside className="rp-warn" role="status">
              <Icon name="issues" size={16} />
              <span>{notice(t)}</span>
              <Button size="xs" onClick={retry}>
                Retry totals
              </Button>
            </aside>
          )}
          <div
            className="rp-tiles"
            role="group"
            aria-label={
              project ? "Filter source reports" : "Filter project rows"
            }
          >
            {categories.map((c) => (
              <button
                key={c.id}
                aria-pressed={metric.id === c.id}
                onClick={() => {
                  const value =
                    c.id === metric.id || c.id === "all" ? null : c.id;
                  change({ metric: value });
                  if (value && window.innerWidth <= 820)
                    results.current?.scrollIntoView?.({ block: "start" });
                }}
              >
                <span>
                  <Mark icon={c.icon} tone={c.tone} />
                  {c.title}
                </span>
                <b>{count(c.id === "all" ? t.all : t[c.id], t, c.id)}</b>
                <small>{labelFor(c.id)}</small>
              </button>
            ))}
          </div>
          <section className="rp-insight">
            <div className="rp-summary">
              <h3>
                <Icon name="bulb" size={17} />
                Executive summary
              </h3>
              <p>{narrative(t, groups)}</p>
              {project ? (
                <Link className="rp-text" to={reportPath(rows[0]!.id, filters)}>
                  Open latest report <Icon name="arrow-right" size={14} />
                </Link>
              ) : (
                <button
                  className="rp-text"
                  onClick={() => change({ project: groups[0]!.key })}
                >
                  Open {groups[0]!.title} <Icon name="arrow-right" size={14} />
                </button>
              )}
            </div>
            <Ratings t={t} />
          </section>
          <div ref={results} className="rp-results">
            <div className="rp-flex rp-table-head">
              <h2>
                {project ? "Source reports" : "By project"}{" "}
                <span className="rp-number">
                  {project ? rowsView.length : projectView.length}
                </span>
              </h2>
              {!project && (
                <select
                  aria-label="Sort projects"
                  value={filters.sort ?? ""}
                  onChange={(e) =>
                    change({
                      sort: (e.target.value || null) as ReportFilters["sort"],
                    })
                  }
                >
                  <option value="">Most awaiting review</option>
                  <option value="confirmed">Most confirmed</option>
                  <option value="gaps">Most gaps</option>
                  <option value="latest">Latest report</option>
                  <option value="name">Name A–Z</option>
                </select>
              )}
            </div>
            {!ready && (
              <button
                className="rp-clear"
                onClick={() => change({ metric: null })}
              >
                {metric.title}
                <Icon name="close" size={13} />
              </button>
            )}
            {!(project ? rowsView.length : projectView.length) ? (
              <p className="rp-none">
                {t.loading
                  ? "Loading totals…"
                  : "No matching records in the available data."}
              </p>
            ) : (
              <div className="rp-table">
                <div className="rp-tr rp-th">
                  <span>{project ? "Report" : "Project / latest report"}</span>
                  <span>{project ? "Date" : "Reports"}</span>
                  <span>To review</span>
                  <span>Confirmed</span>
                  <span>Gaps</span>
                  <span />
                </div>
                {project
                  ? rowsView.map(({ row: r, total }) => (
                      <Link
                        className="rp-tr"
                        to={reportPath(r.id, filters)}
                        key={r.id}
                      >
                        <div className="rp-project">
                          <Mark icon="reports" tone="blue" />
                          <div>
                            <b>{r.name}</b>
                            <small>
                              {total.loading
                                ? "Loading…"
                                : total.missing
                                  ? "Partial data"
                                  : "Ready"}
                            </small>
                          </div>
                        </div>
                        <span className="rp-total">{dateOf(r)}</span>
                        <Numbers t={total} />
                        <Icon name="chevron-right" size={16} />
                      </Link>
                    ))
                  : projectView.map((p) => (
                      <button
                        className="rp-tr"
                        key={p.key}
                        onClick={() => change({ project: p.key })}
                      >
                        <div className="rp-project">
                          <Mark icon="projects" tone={projectColor(p.key)} />
                          <div>
                            <b>{p.title}</b>
                            <small>
                              {p.list[0]!.name} · {dateOf(p.list[0]!)}
                            </small>
                          </div>
                        </div>
                        <span className="rp-total">
                          {p.list.length}
                          <span>
                            {p.list.length === 1 ? "report" : "reports"}
                          </span>
                        </span>
                        <Numbers t={p.total} />
                        <Icon name="chevron-right" size={16} />
                      </button>
                    ))}
              </div>
            )}
            {project && rows.length > 1 && (
              <p className="rp-list-hint">
                Shared issues count once across reports.
              </p>
            )}
          </div>
          {t.gaps > 0 && (
            <section className="rp-reasons">
              <button
                className="rp-flex"
                onClick={() => expand(!expanded)}
                aria-expanded={expanded}
              >
                <span>
                  <Icon name="target" size={17} />
                  Coverage limits
                </span>
                <Icon
                  name={expanded ? "chevron-up" : "chevron-down"}
                  size={16}
                />
              </button>
              {expanded &&
                rows
                  .filter((r) => r.gaps)
                  .map((r) => (
                    <Link
                      className="rp-note"
                      key={r.id}
                      to={reportPath(r.id, filters)}
                    >
                      <b>
                        {r.name} · {dateOf(r)}
                      </b>
                      <span>
                        {r.projectName} · {plural(r.gaps!, "coverage gap")} →
                      </span>
                    </Link>
                  ))}
            </section>
          )}
        </>
      )}
      {paged && (
        <nav aria-label="Overview pages" className="rp-pagination">
          <Button
            size="sm"
            disabled={!page.index}
            onClick={() => change({ page: page.index - 1 })}
          >
            Previous
          </Button>
          <span>
            Check page {page.index + 1} of {page.count}
          </span>
          <Button
            size="sm"
            disabled={!page.hasNext}
            onClick={() => change({ page: page.index + 1 })}
          >
            Next
          </Button>
        </nav>
      )}
    </div>
  );
}
