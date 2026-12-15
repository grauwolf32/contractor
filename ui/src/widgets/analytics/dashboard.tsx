import type { ReactNode } from "react";
import { Link } from "react-router";
import type { UseQueryResult } from "@tanstack/react-query";
import type { Review, Efficiency } from "../../api/review-analytics";
import { Icon } from "../../app/icon";
import { ErrorNotice } from "../../app/error-notice";
import { useDocumentTitle } from "../../app/document-title";
import { RefreshButton } from "../../app/refresh-button";
import { CursorControls } from "../../app/cursor-controls";
import { AnalyticsControls } from "../../ui/analytics-controls";
import { jumpTo } from "../../ui/analytics-helpers";
import { formatNumber } from "../../app/format";
import { shares, type Filters } from "./filters";
import "./dashboard.css";

export function Dashboard({
  review = false,
  filters: f,
  result,
  children,
}: {
  review?: boolean;
  filters: Filters;
  result: UseQueryResult<Review | Efficiency>;
  children: ReactNode;
}) {
  const { overview } = f;
  const section = review ? "Issues" : "Checks",
    title = review ? "Review analytics" : "Check efficiency",
    view = review ? "Review analytics" : "Efficiency";
  const url = review ? "/issues" : "/checks";
  useDocumentTitle(view + " · " + section);
  const { data, error, refetch, isFetching } = result;
  const pinned = !!f.pages.cursor;
  return (
    <div className="runs-page">
      <div className="runs-surface">
        <header className="runs-head">
          <div className="runs-head-text">
            <h1 className="runs-title">{section}</h1>
            <p className="runs-subtitle">
              {review
                ? "Track review workload, decisions and changes in severity."
                : "Compare LLM spend with results confirmed by your team."}
            </p>
          </div>
        </header>
        <nav className="runs-views" aria-label={section + " views"}>
          <Link
            className="runs-view-link"
            to={
              url +
              (f.projectId ? "?project=" + encodeURIComponent(f.projectId) : "")
            }
          >
            All {section.toLowerCase()}
          </Link>
          <span className="runs-view-link" aria-current="page">
            {view}
          </span>
        </nav>
        <section
          id="analytics"
          className={review ? "review" : "check-efficiency"}
          ref={overview}
          tabIndex={-1}
          aria-label={title}
          aria-busy={isFetching}
        >
          <div className="spend-title">
            <h2>
              {title}{" "}
              <RefreshButton
                size="sm"
                isFetching={isFetching}
                {...(pinned ? { label: "Resume live" } : {})}
                onRefresh={() => (pinned ? f.update({}) : void refetch())}
              />
            </h2>
            <AnalyticsControls
              days={f.days}
              projectId={f.projectId}
              data={data}
              filter={f.filter}
            />
          </div>
          {error && (
            <>
              <ErrorNotice
                context={"Could not load " + title}
                error={error}
                onRetry={() => void refetch()}
              />
              <button className="go" onClick={() => f.filter("projectId", "")}>
                Reset filters
              </button>
            </>
          )}
          {!data && !error && <p role="status">Loading analytics…</p>}
          {data?.moreProjects && (
            <p>
              Showing up to 200 project choices. Totals include all matching
              projects.
            </p>
          )}
          {children}
        </section>
      </div>
    </div>
  );
}

export function Tabs<T extends string>({
  name,
  options,
  active,
  select,
}: {
  name: string;
  options: readonly T[];
  active: string;
  select: (v: T) => void;
}) {
  return (
    <div className="tabs ui-filter-chips" role="group" aria-label={name}>
      {options.map((label) => (
        <button
          key={label}
          aria-pressed={label === active}
          onClick={() => select(label)}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

export function Breakdown({
  filters: f,
  title,
  tabs,
  order,
  orders,
  selection,
  reset,
  summary,
  columns,
  rowClass,
  result,
  children,
}: {
  filters: Filters;
  title: string;
  tabs: ReactNode;
  order: string;
  orders: Record<string, string>;
  selection: string;
  reset: () => void;
  summary: string;
  columns: string[];
  rowClass: string;
  result: UseQueryResult<Review | Efficiency>;
  children: ReactNode;
}) {
  const { table, overview } = f;
  const d = result.data;
  return (
    <section
      className="panel breakdown"
      ref={table}
      tabIndex={-1}
      aria-label={title}
    >
      <div className="tabletitle">
        <h3>{title}</h3>
        {tabs}
        <label className="picker">
          <Icon name="sort" size={14} />
          <select
            aria-label="Sort by"
            value={order}
            onChange={(e) => f.update({ order: e.target.value })}
          >
            {Object.entries(orders).map(([v, n]) => (
              <option key={v} value={v}>
                {n}
              </option>
            ))}
          </select>
          <Icon name="chevron-down" size={14} />
        </label>
      </div>
      <div className="selection">
        {selection && (
          <button
            className="chip"
            onClick={reset}
            aria-label={"Clear " + selection}
          >
            {selection} <Icon name="close" size={13} />
          </button>
        )}
        <span>{summary}</span>
        <button className="go" onClick={() => jumpTo(overview.current)}>
          ↑ Overview
        </button>
      </div>
      <div className={"columnhead " + rowClass}>
        {columns.map((c) => (
          <span key={c}>{c}</span>
        ))}
      </div>
      {result.isPlaceholderData ? (
        <p className="no-rows" role="status">
          Loading details…
        </p>
      ) : (
        d && (
          <>
            {" "}
            {d.items.length ? (
              children
            ) : (
              <p className="no-rows" role="status">
                No matches for this selection.
              </p>
            )}
            <CursorControls
              label={title + " pages"}
              {...f.pages.controls(d.page)}
              {...(f.pages.cursor ? { onFirst: f.pages.reset } : {})}
            />
          </>
        )
      )}
    </section>
  );
}

export function Ring({
  rows,
  label,
  value,
}: {
  label: string;
  value: string;
  rows: { label: string; color: string; count: number; action?: () => void }[];
}) {
  const total = rows.reduce((n, r) => n + r.count, 0);
  const labels = shares(rows.map((r) => r.count));
  let start = 0;
  const segments = rows
    .filter((r) => r.count)
    .map((r) => {
      const end = start + (100 * r.count) / total;
      const segment = "var(--" + r.color + ") " + start + "% " + end + "%";
      start = end;
      return segment;
    });
  return (
    <div className="splitbody">
      <div
        className="ring"
        style={{
          background: total
            ? "conic-gradient(" + segments.join(",") + ")"
            : "var(--line)",
        }}
      >
        <div>
          <b>{value}</b>
          <small>{label}</small>
        </div>
      </div>
      <div className="decisions">
        {rows.map((r, i) => {
          const text = (
            <>
              <i className={"swatch " + r.color} />
              <span>{r.label}</span>
              <b>{formatNumber(r.count)}</b>
              <small>{labels[i]}</small>
            </>
          );
          return r.action ? (
            <button key={r.label} className="decision" onClick={r.action}>
              {text}
            </button>
          ) : (
            <div key={r.label} className="decision">
              {text}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function Delta({
  diff,
  format,
  positive = false,
}: {
  diff: number | null;
  format: (v: number) => string;
  positive?: boolean;
}) {
  if (diff === null) return <>No comparison</>;
  return (
    <strong
      className={diff === 0 ? "muted" : diff > 0 === positive ? "good" : "bad"}
    >
      {diff > 0 ? "+" : diff < 0 ? "−" : ""}
      {format(Math.abs(diff))}
    </strong>
  );
}
