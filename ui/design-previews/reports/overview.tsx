import { useState, useRef, useEffect } from "react";
import { Icon, type IconName } from "../../src/app/icon";
import { Brief, save, reportText } from "./brief";
import {
  dateOf,
  projects,
  records,
  rank,
  totals,
  narrative,
  label,
  count,
  type Totals,
  type Report,
  type Category,
  type State,
} from "./data";
import "./reports.css";

const categories: {
  id: Category;
  title: string;
  icon: IconName;
  tone: string;
}[] = [
  { id: "all", title: "Ready reports", icon: "reports", tone: "blue" },
  { id: "pending", title: "Awaiting review", icon: "history", tone: "amber" },
  { id: "confirmed", title: "Confirmed issues", icon: "issues", tone: "red" },
  { id: "gaps", title: "Coverage gaps", icon: "target", tone: "violet" },
];
function Mark({ icon, tone }: { icon: IconName; tone: string }) {
  return (
    <span className={"rp-mark " + tone}>
      <Icon name={icon} size={16} />
    </span>
  );
}
function plural(n: number, noun: string) {
  return n + " " + noun + (n === 1 ? "" : "s");
}
function RatingBar({ t, mini = false }: { t: Totals; mini?: boolean }) {
  return (
    <div
      className={"rp-bar" + (mini ? " mini" : "")}
      aria-label={t.severity
        .map((s) => s.label + " " + count(s.count, t))
        .join(", ")}
    >
      {t.severity
        .filter((s) => s.count)
        .map((s) => (
          <i
            key={s.label}
            data-level={s.label}
            title={s.label + " · " + count(s.count, t)}
            style={{ flex: s.count }}
          />
        ))}
    </div>
  );
}
function Ratings({ t }: { t: Totals }) {
  return (
    <div className="rp-ratings" data-od-id="severity-distribution">
      <div className="rp-flex">
        <h3>Confirmed severity</h3>
        <span className="rp-source">Analyst ratings</span>
      </div>
      <RatingBar t={t} />
      <div className="rp-legend">
        {t.severity.map((s) => (
          <span key={s.label}>
            <i data-level={s.label} />
            {s.label}
            <b>{count(s.count, t)}</b>
          </span>
        ))}
      </div>
    </div>
  );
}
function Numbers({ t }: { t: Totals }) {
  return (
    <>
      <span className="rp-value" data-label="Review">
        <b className={t.pending ? "amber" : ""}>{count(t.pending, t)}</b>
      </span>
      <span className="rp-value" data-label="Confirmed">
        <b>{count(t.confirmed, t)}</b>
        {t.confirmed > 0 && <RatingBar t={t} mini />}
      </span>
      <span className="rp-value" data-label="Gaps">
        <b className={t.gaps ? "violet" : ""}>{count(t.gaps, t)}</b>
      </span>
    </>
  );
}
function Missing({ t }: { t: Totals }) {
  return t.missing ? (
    <aside role="status" className="rp-warn">
      <Icon name="issues" size={16} />
      <span>
        Review data unavailable for {t.missing} of {t.all} reports. Counts with
        + are minimums. A dash means unknown.
      </span>
    </aside>
  ) : null;
}
function Reader({
  row,
  back,
  brief,
}: {
  row: Report;
  back: () => void;
  brief: () => void;
}) {
  const t = totals([row]);
  return (
    <div className="rp-body rp-reader" data-od-id="report">
      <header className="rp-flex">
        <button className="rp-text" onClick={back}>
          <Icon name="arrow-left" size={16} />
          Overview
        </button>
        <div className="rp-acts">
          <button
            className="rp-btn"
            onClick={() => save(reportText(row), row.id + ".md")}
            title="Download report"
            aria-label="Download report"
          >
            <Icon name="download" size={16} />
          </button>
          <button className="rp-btn solid" onClick={brief}>
            <Icon name="reports" size={16} />
            Executive brief
          </button>
        </div>
      </header>
      <article>
        <div className="rp-sub">
          <span className="rp-ready">
            <Icon name="check" size={13} />
            Ready
          </span>
          {label(row.project)} · {dateOf(row)} 2026
        </div>
        <h1>{row.name}</h1>
        <Missing t={t} />
        <p className="rp-lead">{row.summary}</p>
        <div className="rp-counts">
          {categories.slice(1).map((c) => (
            <div key={c.id}>
              <small>{c.title}</small>
              <b>{count(t[c.id], t)}</b>
            </div>
          ))}
        </div>
        <Ratings t={t} />
        <h3>Coverage limits</h3>
        {row.gaps.map((gap) => (
          <p key={gap}>{gap}</p>
        ))}
        {!row.gaps.length && <p>No gaps recorded in this report.</p>}
        <details>
          <summary>Report details</summary>
          <p>Check ID · audit_{row.id}</p>
          <p>Report format · Markdown</p>
        </details>
      </article>
    </div>
  );
}
export function Study({
  query,
  navigate,
}: {
  query: URLSearchParams;
  navigate: (s: URLSearchParams) => void;
}) {
  const mode = (query.get("sample") ?? "normal") as State;
  const days = query.get("days") === "7" ? 7 : 30;
  const pool = records(mode).filter((r) => r.days < days);
  const project = projects.find((p) => p[0] === query.get("project"));
  const rows = pool.filter((r) => !project || r.project === project[0]);
  const current = rows.find((r) => r.id === query.get("report"));
  const metric =
    categories.find((c) => c.id === query.get("metric")) ?? categories[0]!;
  const list = query.has("list");
  const [search, searchFor] = useState("");
  const [brief, show] = useState(false);
  const [sort, sortBy] = useState("priority");
  const [expanded, expand] = useState(false);
  const ref = useRef<HTMLElement>(null);
  const results = useRef<HTMLDivElement>(null);
  const selected = current?.id;
  useEffect(() => {
    ref.current?.scrollTo(0, 0);
    if (window.innerWidth <= 820) window.scrollTo(0, 0);
  }, [selected, project, days, list]);
  useEffect(() => {
    if (metric.id !== "all" && !list && !selected && window.innerWidth <= 820) {
      results.current?.scrollIntoView({ block: "start" });
    }
  }, [metric.id, list, selected]);
  const t = totals(rows);
  const groups = rank(rows);
  const ready = metric.id === "all";
  const period = days === 7 ? "7–13 Dec 2026" : "14 Nov – 13 Dec 2026";
  const scope = (project?.[1] ?? "All projects") + " · " + period;
  const labelFor = (key: Category) => {
    if (key === "all")
      return project
        ? "Latest · " + dateOf(rows[0]!)
        : "Across " + plural(t.projects, "project");
    if (t.missing) return "Partial data";
    if (key === "confirmed")
      return t.severity[0]!.count + t.severity[1]!.count + " High or Critical";
    const num = project
      ? rows.filter((r) => totals([r])[key] > 0).length
      : groups.filter((g) => g.total[key] > 0).length;
    return num === 0
      ? key === "gaps"
        ? "No gaps reported"
        : "No pending decisions"
      : (key === "pending" ? "Issues in " : "In ") +
          plural(num, project ? "report" : "project");
  };
  function change(opts: Record<string, string | undefined>) {
    show(false);
    expand(false);
    const next = new URLSearchParams(query);
    for (const [key, value] of Object.entries(opts))
      if (value) next.set(key, value);
      else next.delete(key);
    navigate(next);
  }
  function focusProject(id?: string) {
    searchFor("");
    change({
      project: id,
      list: undefined,
      report: undefined,
      metric: undefined,
    });
  }
  function open(id?: string) {
    change({ report: id, list: undefined });
  }
  const match = (s: Totals) => ready || s[metric.id] > 0;
  const rowsView = rows.filter((r) => match(totals([r])));
  const rail = rows.filter((r) =>
    (r.name + " " + label(r.project))
      .toLowerCase()
      .includes(search.trim().toLowerCase()),
  );
  const projectView = groups.filter((g) => match(g.total));
  if (sort === "latest")
    projectView.sort((a, b) => a.list[0]!.days - b.list[0]!.days);
  if (sort === "confirmed")
    projectView.sort((a, b) => b.total.confirmed - a.total.confirmed);
  if (sort === "gaps") projectView.sort((a, b) => b.total.gaps - a.total.gaps);
  if (sort === "name")
    projectView.sort((a, b) => a.title.localeCompare(b.title));
  const focus = groups[0];
  const briefScope = current
    ? current.name + " · " + dateOf(current) + " 2026"
    : scope;
  return (
    <div className="rp ui-panes" data-show={list ? "list" : "detail"}>
      <section
        className="ui-panes-list rp-left"
        aria-label="Reports list"
        data-od-id="report-library"
      >
        <div className="rp-sidebar-head">
          <div className="rp-flex">
            <h1>Reports</h1>
            <span className="rp-source">{plural(rows.length, "report")}</span>
          </div>
          <label className="rp-search">
            <Icon name="search" size={16} />
            <input
              aria-label="Search reports"
              value={search}
              onChange={(e) => searchFor(e.target.value)}
              placeholder="Search reports…"
            />
            {search && (
              <button aria-label="Clear search" onClick={() => searchFor("")}>
                <Icon name="close" size={15} />
              </button>
            )}
          </label>
          <select
            aria-label="Project"
            value={project?.[0] ?? ""}
            onChange={(e) => focusProject(e.target.value)}
          >
            <option value="">All projects</option>
            {projects.map(([key, name]) => (
              <option key={key} value={key}>
                {name}
              </option>
            ))}
          </select>
          <button
            className="rp-index"
            aria-pressed={!current && !project}
            onClick={() => focusProject()}
          >
            <Icon name="catalog" size={17} />
            Reports overview
            <Icon name="chevron-right" size={15} />
          </button>
        </div>
        <div className="rp-side-caption">
          Ready <span>{rail.length}</span>
        </div>
        {rail.map((row) => (
          <button
            key={row.id}
            aria-pressed={current === row}
            onClick={() => open(row.id)}
            className="rp-report"
          >
            <span>
              <Icon name="reports" size={17} />
            </span>
            <div>
              <b>{row.name}</b>
              <small>
                {label(row.project)} <time>{dateOf(row)}</time>
              </small>
            </div>
          </button>
        ))}
        {!rail.length && (
          <p className="rp-none">
            {search ? "No matching reports." : "No reports in this period."}
          </p>
        )}
      </section>
      <section
        className="ui-panes-detail rp-right"
        aria-label="Reports workspace"
        ref={ref}
      >
        {current ? (
          <Reader row={current} brief={() => show(true)} back={() => open()} />
        ) : (
          <div className="rp-body">
            <header className="rp-flex rp-head" data-od-id="report-scope">
              <div>
                <button
                  className="rp-text rp-mobile"
                  onClick={() => change({ list: "1" })}
                >
                  <Icon name="list" size={16} />
                  Report list
                </button>
                <h1>{project?.[1] ?? "Reports overview"}</h1>
                <div className="rp-scope">
                  {project && (
                    <button className="rp-text" onClick={() => focusProject()}>
                      <Icon name="arrow-left" size={14} />
                      All projects
                    </button>
                  )}
                  {project ? period : scope}
                </div>
              </div>
              <div className="rp-acts">
                <select
                  aria-label="Period"
                  value={days}
                  onChange={(e) =>
                    change({ days: e.target.value, metric: undefined })
                  }
                >
                  <option value="7">Last 7 days</option>
                  <option value="30">Last 30 days</option>
                </select>
                <button
                  className="rp-btn solid"
                  disabled={!rows.length}
                  onClick={() => show(true)}
                >
                  <Icon name="reports" size={16} />
                  Executive brief
                </button>
              </div>
            </header>
            {!rows.length ? (
              <div className="rp-empty">
                <Mark icon="reports" tone="blue" />
                <h2>No reports in this period</h2>
                <p>Completed reports will appear here when they are ready.</p>
                {days === 7 && (
                  <button
                    className="rp-btn"
                    onClick={() => change({ days: "30" })}
                  >
                    Show last 30 days
                  </button>
                )}
              </div>
            ) : (
              <>
                <Missing t={t} />
                <div
                  className="rp-tiles"
                  aria-label={
                    project ? "Filter source reports" : "Filter project rows"
                  }
                  role="group"
                  data-od-id="report-metrics"
                >
                  {categories.map((c) => (
                    <button
                      key={c.id}
                      aria-pressed={metric.id === c.id}
                      onClick={() =>
                        change({
                          metric:
                            c.id === metric.id || c.id === "all"
                              ? undefined
                              : c.id,
                        })
                      }
                    >
                      <span>
                        <Mark icon={c.icon} tone={c.tone} />
                        {c.title}
                      </span>
                      <b>{c.id === "all" ? t.all : count(t[c.id], t)}</b>
                      <small>{labelFor(c.id)}</small>
                    </button>
                  ))}
                </div>
                <section className="rp-insight" data-od-id="executive-summary">
                  <div className="rp-summary">
                    <h3>
                      <Icon name="bulb" size={17} />
                      Executive summary
                    </h3>
                    <p>{narrative(rows)}</p>
                    <button
                      className="rp-text"
                      onClick={() =>
                        project ? open(rows[0]!.id) : focusProject(focus!.key)
                      }
                    >
                      {project ? "Open latest report" : "Open " + focus!.title}{" "}
                      <Icon name="arrow-right" size={14} />
                    </button>
                  </div>
                  <Ratings t={t} />
                </section>
                <div ref={results} data-od-id="project-results">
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
                        value={sort}
                        onChange={(e) => sortBy(e.target.value)}
                      >
                        <option value="priority">Most awaiting review</option>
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
                      onClick={() => change({ metric: undefined })}
                    >
                      {metric.title}
                      <Icon name="close" size={13} />
                    </button>
                  )}
                  {!rowsView.length ? (
                    <p className="rp-none">
                      No matching records in the available data.
                    </p>
                  ) : (
                    <div className="rp-table">
                      <div className="rp-tr rp-th">
                        <span>
                          {project ? "Report" : "Project / latest report"}
                        </span>
                        <span>{project ? "Date" : "Reports"}</span>
                        <span>To review</span>
                        <span>Confirmed</span>
                        <span>Gaps</span>
                        <span />
                      </div>
                      {project
                        ? rowsView.map((r) => (
                            <button
                              key={r.id}
                              className="rp-tr"
                              onClick={() => open(r.id)}
                            >
                              <div className="rp-project">
                                <Mark icon="reports" tone="blue" />
                                <div>
                                  <b>{r.name}</b>
                                  <small>
                                    {r.missing ? "Review unavailable" : "Ready"}
                                  </small>
                                </div>
                              </div>
                              <span className="rp-total">{dateOf(r)}</span>
                              <Numbers t={totals([r])} />
                              <Icon name="chevron-right" size={16} />
                            </button>
                          ))
                        : projectView.map((p) => (
                            <button
                              className="rp-tr"
                              key={p.key}
                              onClick={() => focusProject(p.key)}
                            >
                              <div className="rp-project">
                                <Mark
                                  icon={p.icon}
                                  tone={
                                    [
                                      "blue",
                                      "violet",
                                      "mint",
                                      "amber",
                                      "rose",
                                      "teal",
                                    ][
                                      projects.findIndex(
                                        (item) => item[0] === p.key,
                                      )
                                    ]!
                                  }
                                />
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
                </div>
                {rows.some((r) => r.gaps.length > 0) && (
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
                      rows.map(
                        (r) =>
                          r.gaps.length > 0 && (
                            <button
                              key={r.id}
                              className="rp-note"
                              onClick={() => open(r.id)}
                            >
                              <b>
                                {r.name} · {dateOf(r)}
                              </b>
                              <span>{r.gaps.join(" ")}</span>
                            </button>
                          ),
                      )}
                  </section>
                )}
              </>
            )}
          </div>
        )}
      </section>
      {brief && (
        <Brief
          reports={current ? [current] : rows}
          scope={briefScope}
          close={() => show(false)}
        />
      )}
    </div>
  );
}
