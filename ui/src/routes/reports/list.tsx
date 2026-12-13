import { Link, useNavigate } from "react-router";
import type { Project } from "../../api/projects";
import { Icon } from "../../app/icon";
import { formatTimestamp } from "../../app/format";
import {
  Button,
  EmptyState,
  Kbd,
  ListRow,
  ListSection,
  useListNavigation,
} from "../../ui";
import { auditProfileLabel } from "../../modules/checks/labels";
import { reportPath, type ViewProps } from "./filters";
import { dateOf, reportTitle } from "./summary";

export function ReportsList({
  selectedId,
  filters,
  reports,
  projects,
  change,
}: ViewProps & {
  selectedId: string | undefined;
  projects: readonly Project[];
}) {
  const navigate = useNavigate();
  const search = filters.search.trim().toLowerCase();
  const rows = reports.reports.filter(
    ({ audit, project }) =>
      !search ||
      [
        reportTitle(audit),
        project.name,
        auditProfileLabel(audit),
        audit.auditId,
      ].some((s) => s.toLowerCase().includes(search)),
  );
  const { containerProps } = useListNavigation({
    count: rows.length,
    index: rows.findIndex((entry) => entry.audit.auditId === selectedId),
    onMove: (position) => {
      const entry = rows[position];
      if (entry) void navigate(reportPath(entry.audit.auditId, filters));
    },
  });
  const { page, isPending, error } = reports;
  const paged = page.count > 1;
  const start = page.index * page.size + 1;
  const end = Math.min(start + page.size - 1, page.totalChecks);
  const unknown =
    filters.project && !projects.some((p) => p.projectId === filters.project);
  const partial = reports.partial || reports.truncated;
  const subtitle = isPending
    ? "Loading reports…"
    : paged
      ? reports.reports.length + " ready in this page of checks."
      : reports.reports.length === 0 && !partial
        ? "No reports yet."
        : reports.reports.length + " ready.";
  function searchFor(search: string) {
    change({ search }, true, true);
  }
  return (
    <>
      <div className="rp-sidebar-head">
        <div className="rp-flex">
          <h1>Reports</h1>
          {!error && (
            <span className="rp-source" role="status">
              {subtitle}
            </span>
          )}
        </div>
        <div className="rp-search">
          <Icon name="search" size={16} />
          <input
            aria-label="Search reports"
            value={filters.search}
            maxLength={160}
            onChange={(e) => searchFor(e.target.value)}
            placeholder={paged ? "Search this page…" : "Search reports…"}
          />
          {filters.search && (
            <button aria-label="Clear search" onClick={() => searchFor("")}>
              <Icon name="close" size={15} />
            </button>
          )}
        </div>
        <select
          aria-label="Project"
          value={filters.project ?? ""}
          onChange={(e) => change({ project: e.target.value || null }, true)}
        >
          <option value="">All projects</option>
          {unknown && (
            <option value={filters.project!}>{filters.project}</option>
          )}
          {[...projects]
            .sort((a, b) =>
              a.name.localeCompare(b.name, "en", { sensitivity: "base" }),
            )
            .map((p) => (
              <option key={p.projectId} value={p.projectId}>
                {p.name}
              </option>
            ))}
        </select>
        <button
          className="rp-index"
          aria-pressed={!selectedId}
          onClick={() => change({ metric: null, search: "" })}
        >
          <Icon name="catalog" size={17} />
          Reports overview
          <Icon name="chevron-right" size={15} />
        </button>
        {paged && (
          <div className="ui-stack">
            <p className="ui-caption">
              Reports from checks {start}–{end} of {page.totalChecks} loaded
              checks. Counts describe this page.
            </p>
            <nav className="pagination" aria-label="Report pages">
              <Button
                size="sm"
                disabled={!page.index}
                onClick={() =>
                  change({ page: page.index - 1, search: "" }, true)
                }
              >
                Previous
              </Button>
              <span className="ui-caption">
                Page {page.index + 1} of {page.count}
              </span>
              <Button
                size="sm"
                disabled={!page.hasNext}
                onClick={() =>
                  change({ page: page.index + 1, search: "" }, true)
                }
              >
                Next
              </Button>
            </nav>
          </div>
        )}
      </div>
      {error ? (
        <EmptyState
          title="Reports could not be loaded"
          action={
            <Button size="sm" onClick={() => void reports.refetch()}>
              Try again
            </Button>
          }
        >
          <p>{error.message}</p>
        </EmptyState>
      ) : (
        <>
          {partial && (
            <div className="rp-warn" role="status">
              <p>
                Some reports could not be loaded, so this list may be
                incomplete.
              </p>
              {reports.partial && (
                <Button size="xs" onClick={() => void reports.refetch()}>
                  Try again
                </Button>
              )}
            </div>
          )}
          {rows.length > 0 ? (
            <div {...containerProps}>
              <ListSection title="Ready" count={rows.length}>
                {rows.map(({ audit, project }) => {
                  const date = audit.finishedAt ?? audit.updatedAt;
                  const type = auditProfileLabel(audit);
                  return (
                    <ListRow
                      key={audit.auditId}
                      to={reportPath(audit.auditId, filters)}
                      selected={selectedId === audit.auditId}
                      glyph={<Icon name="reports" size={17} />}
                      title={reportTitle(audit)}
                      meta={
                        <div className="rp-flex">
                          <span title={type}>{project.name}</span>
                          <time
                            dateTime={date}
                            title={type + " · " + formatTimestamp(date)}
                          >
                            {dateOf({ date })}
                          </time>
                        </div>
                      }
                    />
                  );
                })}
              </ListSection>
              {rows.length > 1 && (
                <div className="rp-none">
                  <Kbd>J</Kbd> <Kbd>K</Kbd> move between reports
                </div>
              )}
            </div>
          ) : isPending || partial ? null : search ? (
            <p className="rp-none">No matching reports.</p>
          ) : (
            <EmptyState
              title={
                paged
                  ? "No ready reports in these checks"
                  : filters.project
                    ? "No reports in this project yet"
                    : "No reports yet"
              }
              action={
                filters.project === null ? (
                  <Link to="/checks">Go to checks</Link>
                ) : undefined
              }
            >
              <p>
                {paged
                  ? "Use Previous or Next to inspect reports from another page of checks."
                  : "A check writes its report when it finishes."}
              </p>
            </EmptyState>
          )}
        </>
      )}
    </>
  );
}
