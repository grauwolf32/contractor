import { AnswerDeadline } from "../../app/answer-deadline";
import { useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { Icon, type IconName } from "../../app/icon";
import { formatAge, formatTimestamp } from "../../app/format";
import { Button, ButtonLink } from "../../ui";
import { useFocusRequest } from "./use-focus-request";
import { Recorded, type DetailContext } from "./detail-parts";
import type { InboxRow, InboxRowOf, InboxSectionId } from "./model";
import {
  age,
  bands,
  count,
  dailySummary,
  groupNames,
  groups,
  levels,
  partial,
  projectLabel,
  ratingText,
  rowStatus,
  rowTime,
  rowTitle,
  scopedSearch,
  suggestion,
  type QueueView,
  type Scope,
} from "./today-model";

type Group = InboxSectionId;
const icons: Record<Group, IconName> = {
  decide: "issues",
  unblock: "pause",
  ready: "reports",
  running: "runs",
};
const projectIcons: IconName[] = ["projects", "artifacts", "docs", "catalog"];
const colors = ["info", "success", "orange", "warning"];
export type ChangeScope = (patch: Partial<Scope>, replace?: boolean) => void;
function RatingTag({ row }: { row: InboxRowOf<"issue"> }) {
  const rating = suggestion(row);
  return (
    <span className="td-tag" data-rating={rating}>
      {rating !== "unset" && "AI · "}
      {ratingText(rating)}
    </span>
  );
}
function Glyph({ group }: { group: Group }) {
  return (
    <span className="td-icon" data-kind={group}>
      <Icon name={icons[group]} size={16} />
    </span>
  );
}
export function Order({
  scope,
  change,
}: {
  scope: Scope;
  change: ChangeScope;
}) {
  return (
    <select
      aria-label="Review order"
      value={scope.oldest ? "oldest" : "priority"}
      onChange={(e) => change({ oldest: e.target.value === "oldest" })}
    >
      <option value="priority">Severity first</option>
      <option value="oldest">Oldest first</option>
    </select>
  );
}

function CopyBrief({
  text,
  disabled,
}: {
  text: () => string;
  disabled: boolean;
}) {
  const [snapshot, setSnapshot] = useState<{ value: string; ok: boolean }>();
  async function copy() {
    const value = text();
    try {
      await navigator.clipboard.writeText(value);
      setSnapshot({ value, ok: true });
    } catch {
      setSnapshot({ value, ok: false });
    }
  }
  const current = snapshot && snapshot.value === text() ? snapshot : undefined;
  return (
    <>
      <button
        className="td-control"
        disabled={disabled}
        onClick={() => void copy()}
      >
        <Icon name={current?.ok ? "check" : "copy"} size={15} />
        {current?.ok ? "Copied" : "Copy brief"}
      </button>
      {current && !current.ok && (
        <textarea
          readOnly
          aria-label="Select and copy the brief"
          value={current.value}
          onFocus={(e) => e.target.select()}
        />
      )}
    </>
  );
}

function ProjectReviews({
  stats,
  focus,
}: {
  stats: ReturnType<typeof dailySummary>["stats"];
  focus: (group: Group, band?: number, project?: string) => void;
}) {
  const [limit, more] = useState(8);
  const waiting = stats.buckets[2] ?? 0;
  return (
    <section className="td-projects">
      <div className="td-line">
        <h2>Review by project</h2>
        <button onClick={() => focus("decide", 2)} disabled={!waiting}>
          {waiting} waiting 7+ days <Icon name="arrow-right" size={14} />
        </button>
      </div>
      <div className="td-table">
        <div className="td-tr">
          <span>Project</span>
          <span>Review</span>
          <span>AI suggestions</span>
          <span>Oldest</span>
        </div>
        {stats.projects
          .slice(0, limit)
          .map(({ id, name, ratings, oldest, count }, i) => (
            <button
              className="td-tr"
              key={id}
              onClick={() => focus("decide", -1, id)}
            >
              <span>
                <span
                  className="td-icon"
                  data-project={colors[i % colors.length]}
                >
                  <Icon
                    name={projectIcons[i % projectIcons.length]!}
                    size={16}
                  />
                </span>
                {name}
              </span>
              <b>{count}</b>
              <span
                className="td-stack"
                role="img"
                aria-label={levels
                  .filter((r) => ratings.has(r))
                  .map((r) => ratingText(r) + " " + ratings.get(r))
                  .join(", ")}
              >
                {levels.map((r) => {
                  const total = ratings.get(r);
                  return total ? (
                    <i
                      key={r}
                      title={ratingText(r) + " · " + total}
                      data-rating={r}
                      style={{ flex: total }}
                    />
                  ) : null;
                })}
              </span>
              <span className={oldest >= 7 * 86400000 ? "td-old" : ""}>
                {age(oldest)}
              </span>
              <Icon name="chevron-right" size={14} />
            </button>
          ))}
        <div className="td-legend">
          {levels.map(
            (r) =>
              stats.ratings.has(r) && (
                <span key={r} data-rating={r}>
                  {ratingText(r)} <b>{stats.ratings.get(r)}</b>
                </span>
              ),
          )}
        </div>
      </div>
      {stats.projects.length > limit && (
        <Button size="sm" variant="link" onClick={() => more(limit + 8)}>
          Show more projects
        </Button>
      )}
    </section>
  );
}

function Work({
  data,
  group,
  title,
  focus,
  open,
}: {
  data: QueueView;
  group: Exclude<Group, "decide">;
  title: string;
  focus: (group: Group) => void;
  open: (row: InboxRow) => void;
}) {
  const rows = data.model[group];
  if (!rows.length) return null;
  return (
    <section className="td-work">
      <button className="td-section-title" onClick={() => focus(group)}>
        <Icon name={icons[group]} size={16} />
        {title}
        <small>{count(data, group)}</small>
        <Icon name="arrow-right" size={15} />
      </button>
      {rows.slice(0, 3).map((row) => (
        <button key={row.key} onClick={() => open(row)} className="td-task">
          <span>
            <strong>{rowTitle(row)}</strong>
            <small>
              {projectLabel(row, data.projectNames)} ·{" "}
              {formatAge(rowTime(row), data.now)}
            </small>
          </span>
          {group === "unblock" ? (
            <b
              className="td-tag"
              data-rating={
                row.type !== "issue" &&
                row.type !== "report" &&
                row.reason === "failed"
                  ? "critical"
                  : "medium"
              }
            >
              {rowStatus(row)}
            </b>
          ) : group === "ready" && row.type === "report" ? (
            <Icon name="chevron-right" size={15} />
          ) : (
            <b>{rowStatus(row)}</b>
          )}
        </button>
      ))}
      {rows.length > 3 && (
        <button className="td-section-title" onClick={() => focus(group)}>
          View all {rows.length}
          <Icon name="arrow-right" size={14} />
        </button>
      )}
    </section>
  );
}

function Results({
  data,
  open,
}: {
  data: QueueView;
  open: (row: InboxRow) => void;
}) {
  const [limit, more] = useState(30);
  return (
    <div className="td-table">
      {data.model.order.slice(0, limit).map((row) => (
        <button key={row.key} className="td-result" onClick={() => open(row)}>
          <Glyph group={row.section} />
          <span>
            <strong>{rowTitle(row)}</strong>
            <small>
              {projectLabel(row, data.projectNames)} ·{" "}
              {formatAge(rowTime(row), data.now)}
            </small>
            {row.type === "issue" && row.issue.finding.subjectKey && (
              <span className="td-note">{row.issue.finding.subjectKey}</span>
            )}
          </span>
          {row.type === "issue" ? (
            <RatingTag row={row} />
          ) : (
            <b>
              {row.type === "run" && row.expiresAt ? (
                <AnswerDeadline expiresAt={row.expiresAt} />
              ) : (
                rowStatus(row)
              )}
            </b>
          )}
          <Icon name="chevron-right" size={15} />
        </button>
      ))}
      {limit < data.model.order.length && (
        <Button variant="link" onClick={() => more(limit + 30)}>
          Show more items
        </Button>
      )}
    </div>
  );
}

function Empty({ data, change }: { data: QueueView; change: ChangeScope }) {
  const { scope } = data;
  const pending = scope.group
    ? data.pending[scope.group]
    : groups.some((g) => data.pending[g]);
  const limited = groups.some((g) => partial(data, g)) || data.incomplete;
  const scoped = scope.project || scope.query || scope.group;
  const active = data.active.length > 0;
  const clear = !pending && !limited && !scoped && !active;
  return (
    <div className="td-empty">
      <Icon name={clear ? "check" : "inbox"} size={30} />
      <h2>
        {pending
          ? "Loading your Inbox"
          : scoped
            ? "No matching items"
            : limited
              ? "Only part of your Inbox is shown"
              : active
                ? "Runs in progress"
                : "Your Inbox is clear"}
      </h2>
      {scoped ? (
        <Button
          onClick={() =>
            change({ project: "", query: "", group: undefined, band: -1 })
          }
        >
          Clear filters
        </Button>
      ) : active ? (
        <Link to="/runs">View active Runs</Link>
      ) : (
        clear && (
          <>
            <p>No decisions, blocked checks or recent results.</p>
            <ButtonLink variant="primary" to="/checks/new">
              Start a check
            </ButtonLink>
            <Link to="/projects">Browse projects</Link>
          </>
        )
      )}
    </div>
  );
}

export function Today({
  data,
  context,
  change,
}: {
  data: QueueView;
  context: DetailContext;
  change: ChangeScope;
}) {
  const { onSelect: open } = context;
  const { model, scope, projectNames, now } = data;
  const { group, project, band } = scope;
  const { first, labels, notes, stats, message, brief } = dailySummary(data);
  const heading = useRef<HTMLHeadingElement>(null);
  useFocusRequest(heading, context.focusKey === "", context.onFocused);
  useLayoutEffect(() => {
    const pane = heading.current?.closest(".ui-panes-detail");
    if (pane) pane.scrollTop = 0;
  }, [group, project, band]);
  function focus(g?: Group, n = -1, id = project) {
    change({ group: g, band: n, project: id, queue: false });
  }
  const projectName = project
    ? (projectNames.get(project) ?? "Unknown project")
    : "All projects";
  const order = (
    <span className="td-mobile">
      <Order scope={scope} change={change} />
    </span>
  );
  const limited = group
    ? partial(data, group)
      ? "Only loaded items are shown."
      : null
    : message;
  const reviews = model.reviews.length;
  return (
    <div className="td-main">
      <Recorded text={context.recorded} />
      {group && (
        <button className="td-back" onClick={() => focus()}>
          <Icon name="arrow-left" size={15} />
          Today
        </button>
      )}
      <header className="td-line td-head">
        <div>
          <h1 ref={heading} tabIndex={-1}>
            {group ? labels[group] + " · " + count(data, group) : "Today"}
          </h1>
          <p>
            {group
              ? [projectName, bands[band]].filter(Boolean).join(" · ")
              : new Date(now).toLocaleDateString("en-GB", {
                  weekday: "long",
                  day: "numeric",
                  month: "long",
                })}
          </p>
        </div>
        {group ? (
          group === "decide" && order
        ) : (
          <div className="td-controls">
            <select
              aria-label="Project"
              value={project}
              onChange={(e) => focus(undefined, -1, e.target.value)}
            >
              <option value="">All projects</option>
              {project && !projectNames.has(project) && (
                <option value={project}>Unknown project</option>
              )}
              {[...projectNames].map(([id, name]) => (
                <option value={id} key={id}>
                  {name}
                </option>
              ))}
            </select>
            <button
              className="td-control td-mobile"
              onClick={() => change({ queue: true })}
            >
              <Icon name="list" size={15} />
              Queue
            </button>
            <CopyBrief text={brief} disabled={!first} />
          </div>
        )}
      </header>
      {scope.query && (
        <button className="td-back" onClick={() => change({ query: "" })}>
          Search · {scope.query}
          <Icon name="close" size={14} />
        </button>
      )}
      {(limited || data.incomplete) && (
        <div className="td-notice">
          {limited || "Some Inbox data could not be loaded."}{" "}
          {data.incomplete && (
            <Button size="xs" onClick={() => void data.retry()}>
              Retry missing items
            </Button>
          )}
        </div>
      )}
      {!first ? (
        <Empty data={data} change={change} />
      ) : group ? (
        <Results data={data} open={open} />
      ) : (
        <>
          <div className="td-metrics">
            {groups.map((g) => (
              <button
                key={g}
                onClick={() => focus(g)}
                disabled={!model[g].length}
              >
                <span>
                  <Glyph group={g} />
                  {labels[g]}
                </span>
                <strong>{count(data, g)}</strong>
                <small>{notes[g]}</small>
              </button>
            ))}
          </div>
          <div className="td-focus">
            <div>
              <div className="td-kicker">
                <Icon name="bulb" size={16} />
                Up next{first.type === "issue" && <RatingTag row={first} />}
              </div>
              <h2>{rowTitle(first)}</h2>
              <p>
                {projectLabel(first, projectNames)} ·{" "}
                {first.type === "issue" ? (
                  "Waiting " +
                  age(Math.max(0, now - Date.parse(rowTime(first)))) +
                  " · " +
                  (scope.oldest
                    ? "Oldest first"
                    : "Severity first, then oldest")
                ) : first.type === "run" && first.expiresAt ? (
                  <AnswerDeadline expiresAt={first.expiresAt} full />
                ) : (
                  rowStatus(first) + " · " + formatAge(rowTime(first), now)
                )}
              </p>
              <button className="td-primary" onClick={() => open(first)}>
                {first.type === "issue"
                  ? "Review issue"
                  : first.type === "report"
                    ? "Read report"
                    : first.type === "run"
                      ? first.reason === "answer"
                        ? "Answer question"
                        : "Open Run"
                      : "Open check"}
                <Icon name="arrow-right" size={16} />
              </button>
            </div>
            {reviews > 0 && (
              <div className="td-age">
                <div className="td-line">
                  <h3>Time waiting for review</h3>
                  {order}
                </div>
                {stats.buckets.map((n, i) => (
                  <button
                    key={i}
                    onClick={() => focus("decide", i)}
                    disabled={!n}
                  >
                    <span>{bands[i]}</span>
                    <span className="td-track">
                      <i style={{ width: (100 * n) / reviews + "%" }} />
                    </span>
                    <b>{n}</b>
                  </button>
                ))}
              </div>
            )}
          </div>
          <div className={reviews ? "td-columns" : "td-done"}>
            {reviews > 0 && <ProjectReviews stats={stats} focus={focus} />}
            <div className="td-aside">
              {(["unblock", "ready", "running"] as const).map((g) => (
                <Work
                  key={g}
                  data={data}
                  focus={focus}
                  group={g}
                  title={labels[g]}
                  open={open}
                />
              ))}
              {data.active.length > 0 && (
                <Link to="/runs">
                  View active Runs
                  <Icon name="arrow-right" size={14} />
                </Link>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export function QueueTools({
  data,
  change,
  selected,
}: {
  data: QueueView;
  change: ChangeScope;
  selected: boolean;
}) {
  const { scope } = data;
  const [query, setQuery] = useState(scope.query);
  const [last, setLast] = useState(scope.query);
  if (scope.query !== last) {
    setLast(scope.query);
    setQuery(scope.query);
  }
  return (
    <div className="td-tools">
      <label className="td-search">
        <Icon name="search" size={16} />
        <input
          type="search"
          aria-label="Search queue"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            change({ query: e.target.value }, true);
          }}
          placeholder="Search queue…"
        />
      </label>
      <button
        className="td-link"
        aria-current={
          !scope.group && !selected && !scope.queue ? "page" : undefined
        }
        onClick={() =>
          change({ group: undefined, query: "", band: -1, queue: false })
        }
      >
        <Icon name="catalog" size={16} />
        Today
        <Icon name="chevron-right" size={14} />
      </button>
      {(scope.project || scope.group) && (
        <button
          className="td-clear"
          onClick={() => change({ project: "", group: undefined, band: -1 })}
        >
          {[
            scope.project &&
              (data.projectNames.get(scope.project) ?? "Unknown project"),
            scope.group && groupNames[scope.group],
            bands[scope.band],
          ]
            .filter(Boolean)
            .join(" · ")}{" "}
          <Icon name="close" size={15} />
        </button>
      )}
    </div>
  );
}

export function IssueMeta({
  row,
  now,
}: {
  row: InboxRowOf<"issue">;
  now: number;
}) {
  const time = rowTime(row);
  return (
    <span className="td-meta">
      <RatingTag row={row} />
      <span>{row.issue.project.name}</span>
      <time dateTime={time} title={formatTimestamp(time)}>
        {age(Math.max(0, now - Date.parse(time)))}
      </time>
    </span>
  );
}

export function Back({ scope }: { scope: Scope }) {
  return (
    <Link className="td-back td-reader-back" to={"/" + scopedSearch(scope)}>
      <Icon name="arrow-left" size={14} />
      {scope.queue ? "Queue" : scope.group ? groupNames[scope.group] : "Today"}
    </Link>
  );
}
