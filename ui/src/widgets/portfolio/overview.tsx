import type { ReactNode } from "react";
import { Link, type To } from "react-router";
import { Icon, type IconName } from "../../app/icon";
import { RecordedTime } from "../../app/recorded-time";
import type { VocabularyLabel } from "../../app/vocabulary";
import { Button, StatusChip } from "../../ui";
import { Metric, PortfolioHeader } from "./header";
import { loadedCount, type Segment } from "./series";
import "./overview.css";

export function QueueViews({
  listUrl,
  selected,
  section,
  projectId,
}: {
  listUrl: string;
  section: "Issues" | "Checks";
  selected: boolean;
  projectId: string | undefined;
}) {
  const review = section === "Issues";
  const params = new URLSearchParams({
    view: review ? "review" : "efficiency",
  });
  if (projectId) params.set("projectId", projectId);
  return (
    <nav className="ui-pane-views" aria-label={section + " views"}>
      <Link
        aria-current={selected ? undefined : "page"}
        to={listUrl + (listUrl.includes("?") ? "&" : "?") + "summary=1"}
      >
        <Icon name="catalog" size={15} />
        Overview
      </Link>
      <Link to={(review ? "/issues?" : "/checks?") + params.toString()}>
        <Icon name="bars" size={16} />
        {review ? "Review analytics" : "Efficiency"}
      </Link>
    </nav>
  );
}

interface Entry {
  key: string;
  project: { projectId: string; name: string };
  title: string;
  to: To;
  time: string;
  status: VocabularyLabel;
  context?: string;
}
interface Tile {
  icon: IconName;
  tone: string;
  heading: string;
  value: number;
  caption: string;
  pressed: boolean;
  onClick: () => void;
}

function byProject(rows: readonly Entry[]) {
  const groups = new Map<string, { name: string; id: string; count: number }>();
  for (const {
    project: { projectId: id, name },
  } of rows) {
    const group = groups.get(id);
    if (group) group.count++;
    else groups.set(id, { id, name, count: 1 });
  }
  return [...groups.values()].sort(
    (a, b) => b.count - a.count || a.name.localeCompare(b.name),
  );
}

function Distribution({
  segments,
  total,
}: {
  segments: Segment[];
  total: string;
}) {
  const sum = segments.reduce((n, part) => n + part.count, 0);
  let position = 0;
  const stops: string[] = [];
  for (const part of segments) {
    if (!part.count) continue;
    const start = position;
    position += part.count;
    stops.push(
      "var(--" +
        part.color +
        ") " +
        (100 * start) / sum +
        "% " +
        (100 * position) / sum +
        "%",
    );
  }
  return (
    <div className="pf-distribution">
      <div
        className="pf-ring"
        aria-hidden="true"
        style={{ background: "conic-gradient(" + stops.join(",") + ")" }}
      >
        <strong>{total}</strong>
      </div>
      <ul>
        {segments.map((part) => (
          <li key={part.label}>
            <span style={{ background: "var(--" + part.color + ")" }} />
            {part.label}
            <b>{part.count}</b>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function Overview({
  title,
  scope,
  filter,
  tiles,
  totalsFooter,
  pending,
  partial,
  retry,
  project,
  onProject,
  breakdown,
  feed,
  timeLabel,
  rows,
}: {
  title: string;
  scope: string;
  filter: string;
  tiles: Tile[];
  totalsFooter?: ReactNode;
  pending: boolean;
  partial: boolean;
  retry: () => Promise<void>;
  project: boolean;
  onProject: (id: string | undefined) => void;
  breakdown:
    | { chart: string; segments: Segment[] }
    | { panels: ReactNode; lines: string[] };
  feed: string;
  timeLabel: string;
  rows: Entry[];
}) {
  const groups = byProject(rows);
  const top = groups.slice(0, 5);
  const max = groups[0]?.count ?? 1;
  const count = (n: number) => loadedCount(n, partial);
  const notice =
    "Incomplete data. Charts and counts cover loaded records only.";
  function brief() {
    return [
      title + " · " + scope,
      ...(partial ? [notice] : []),
      ...tiles.map(
        (t) => t.heading + " · " + count(t.value) + " · " + t.caption,
      ),
      ...("lines" in breakdown ? breakdown.lines : []),
      "",
      filter + " · " + count(rows.length),
      ...(rows.length
        ? [
            ...("chart" in breakdown
              ? [
                  breakdown.chart +
                    " · " +
                    breakdown.segments
                      .map((s) => s.label + " (" + s.count + ")")
                      .join(", "),
                ]
              : []),
            "By project",
            ...top.map((g) => g.name + " · " + g.count),
            ...(groups.length > 5
              ? ["And " + (groups.length - 5) + " more projects."]
              : []),
          ]
        : []),
    ].join("\n");
  }
  const entries = rows.length > 0 && (
    <section>
      <div className="pf-heading">
        <h2>{feed}</h2>
        <small>
          {Math.min(5, rows.length)} of {count(rows.length)}
        </small>
      </div>
      <div className="pf-grid">
        {rows.slice(0, 5).map((r) => (
          <Link
            className="pf-entry"
            key={r.key}
            to={r.to}
            aria-label={"Open " + r.title + " in " + r.project.name}
          >
            <span>
              <strong>{r.title}</strong>
              <small>
                {r.project.name} · {r.context && r.context + " · "} {timeLabel}{" "}
                <RecordedTime value={r.time} />
              </small>
            </span>
            <StatusChip size="sm" tone={r.status.tone}>
              {r.status.label}
            </StatusChip>
            <Icon name="chevron-right" size={16} />
          </Link>
        ))}
      </div>
    </section>
  );
  return (
    <div className="pf">
      <div className="pf-content">
        <PortfolioHeader
          title={title}
          subtitle={pending ? "Loading overview…" : scope}
          brief={!pending && tiles.some((t) => t.value > 0) ? brief : undefined}
        />
        {pending ? null : (
          <>
            {partial && (
              <div className="pf-warning">
                {notice}
                <Button size="sm" onClick={() => void retry()}>
                  Retry
                </Button>
              </div>
            )}
            <div className="pf-stats" role="group" aria-label="Filter overview">
              {tiles.map(({ value, ...tile }) => (
                <Metric key={tile.heading} {...tile} number={count(value)} />
              ))}
              {totalsFooter}
            </div>
            {"panels" in breakdown && breakdown.panels}
            <div
              className={
                "panels" in breakdown && !project && rows.length
                  ? "pf-split"
                  : undefined
              }
            >
              <section>
                <div className="pf-heading">
                  <h2>
                    {filter} <span>{count(rows.length)}</span>
                  </h2>
                  {project && (
                    <Button size="sm" onClick={() => onProject(undefined)}>
                      All projects
                    </Button>
                  )}
                </div>

                {rows.length ? (
                  <div
                    className={
                      "chart" in breakdown && !project
                        ? "pf-breakdown"
                        : "pf-single"
                    }
                  >
                    {!project && (
                      <div className="pf-panel">
                        <h3>By project</h3>
                        {top.map((g) => (
                          <button
                            type="button"
                            className="pf-bar"
                            key={g.id}
                            aria-label={"Filter by " + g.name}
                            onClick={() => onProject(g.id)}
                          >
                            <span>{g.name}</span>
                            <b>{g.count}</b>
                            <span aria-hidden="true">
                              <span
                                style={{ width: (100 * g.count) / max + "%" }}
                              />
                            </span>
                          </button>
                        ))}
                        {groups.length > 5 && (
                          <small>Top 5 of {groups.length} projects</small>
                        )}
                      </div>
                    )}
                    {"chart" in breakdown && (
                      <div className="pf-panel">
                        <h3>{breakdown.chart}</h3>
                        <Distribution
                          segments={breakdown.segments}
                          total={count(rows.length)}
                        />
                      </div>
                    )}
                  </div>
                ) : (
                  <p>
                    {partial
                      ? "No matching records loaded."
                      : "No records match this selection."}
                  </p>
                )}
              </section>
              {"panels" in breakdown && entries}
            </div>
            {"chart" in breakdown && entries}
          </>
        )}
      </div>
    </div>
  );
}
