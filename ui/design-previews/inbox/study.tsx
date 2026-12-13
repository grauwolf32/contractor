import { useState, useLayoutEffect, useRef, type ReactNode } from "react";
import { Icon, type IconName } from "../../src/app/icon";
import { PaneLayout } from "../../src/ui/panes";
import { projects, type Entry, type Group, type Rating } from "./sample";
import "./today.css";

const groups: Group[] = ["decide", "unblock", "ready", "running"];
const labels = {
  decide: "Needs review",
  unblock: "Blocked",
  ready: "Reports ready",
  running: "Running",
};
const icons: Record<Group, IconName> = {
  decide: "issues",
  unblock: "pause",
  ready: "reports",
  running: "runs",
};
const levels: Rating[] = ["critical", "high", "medium", "low", ""];
const buckets = ["Under 24h", "1–6 days", "7+ days"];
const age = (hours: number) =>
  hours < 24 ? hours + "h" : Math.floor(hours / 24) + "d";
const bucket = (i: Entry) => (i.hours < 24 ? 0 : i.hours < 168 ? 1 : 2);
type Review = Extract<Entry, { group: "decide" }>;
const isReview = (i: Entry): i is Review => i.group === "decide";
function rank(a: Review, b: Review) {
  return (
    levels.indexOf(a.rating) - levels.indexOf(b.rating) || b.hours - a.hours
  );
}
function RatingTag({ item }: { item: Review }) {
  return (
    <span className="td-tag" data-rating={item.rating}>
      {item.rating
        ? "AI · " + item.rating[0]!.toUpperCase() + item.rating.slice(1)
        : "Unrated"}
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
function WorkRow({
  item,
  current,
  onClick,
}: {
  item: Entry;
  current?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      className="td-row"
      aria-current={current || undefined}
      onClick={onClick}
    >
      {!isReview(item) && <Glyph group={item.group} />}
      <span>
        <strong>{item.title}</strong>
        <span className="td-meta">
          {isReview(item) ? (
            <RatingTag item={item} />
          ) : item.group === "unblock" ? (
            <b data-kind="unblock">
              {item.state === "paused" ? "Paused" : "Failed"}
            </b>
          ) : null}
          <span>{projects[item.project]}</span>
          <time>{age(item.hours)}</time>
        </span>
        {item.group === "running" && (
          <progress
            value={item.progress}
            max={10}
            aria-label="Check progress"
          />
        )}
      </span>
    </button>
  );
}

type Props = {
  items: Entry[];
  missingReport?: string | undefined;
  loading?: boolean;
  query: URLSearchParams;
  change: (next: URLSearchParams) => void;
  reader: (
    entry: Entry,
    scope: Entry[],
    open: (id?: string) => void,
  ) => ReactNode;
};
export function Study({
  items,
  missingReport,
  loading,
  query,
  change,
  reader,
}: Props) {
  const id = query.get("project") || "";
  const project = Object.hasOwn(projects, id) ? id : "";
  const limited = !!missingReport && (!project || project === missingReport);
  const grouped = groups.find((g) => g === query.get("group"));
  const ageBand =
    grouped === "decide"
      ? buckets.findIndex((b) => b === query.get("age"))
      : -1;
  const oldest = query.get("order") === "oldest";
  const queue = query.has("queue") && !query.has("item");
  const [copy, setCopy] = useState<"ok" | "manual" | null>(null);
  const [search, find] = useState("");
  const anchor = useRef<HTMLDivElement>(null);
  const filtered = items.filter((i) => !project || i.project === project);
  const reviews = filtered
    .filter(isReview)
    .sort(oldest ? (a, b) => b.hours - a.hours : rank);
  const sections = {
    decide: reviews,
    unblock: filtered.filter((i) => i.group === "unblock"),
    ready: filtered.filter((i) => i.group === "ready"),
    running: filtered.filter((i) => i.group === "running"),
  };
  const first =
    reviews[0] ??
    sections.unblock[0] ??
    sections.ready[0] ??
    sections.running[0];
  const count = (g: Group) =>
    limited && g === "ready"
      ? sections.ready.length
        ? sections.ready.length + "+"
        : "—"
      : String(sections[g].length);
  const bands = buckets.map((_, n) => reviews.filter((i) => bucket(i) === n));
  const byProject = Object.entries(projects)
    .map(([id, name]) => {
      const rows = reviews.filter((i) => i.project === id);
      return { id, name, rows, hours: Math.max(...rows.map((i) => i.hours)) };
    })
    .filter((g) => g.rows.length)
    .sort((a, b) => b.rows.length - a.rows.length || b.hours - a.hours);
  const all = groups.flatMap((g) =>
    grouped && g !== grouped
      ? []
      : sections[g].filter((i) => ageBand === -1 || bucket(i) === ageBand),
  );
  const shown = all.filter((i) =>
    (i.title + " " + projects[i.project])
      .toLowerCase()
      .includes(search.trim().toLowerCase()),
  );
  const selected = all.find((i) => i.key === query.get("item"));
  function update(values: Record<string, string | undefined>) {
    setCopy(null);
    const next = new URLSearchParams(query);
    for (const [k, v] of Object.entries(values))
      if (v) next.set(k, v);
      else next.delete(k);
    change(next);
  }
  function focus(group?: Group, age?: string, scope = project) {
    find("");
    update({
      group,
      age,
      project: scope,
      origin: undefined,
      tab: undefined,
      item: undefined,
      queue: undefined,
    });
  }
  function open(item?: string) {
    update({
      item,
      tab: undefined,
      queue: item ? undefined : query.get("origin") || undefined,
      origin: item && (queue || query.has("origin")) ? "1" : undefined,
    });
  }
  const mode = selected?.key ?? (queue ? "queue" : (grouped ?? "today"));
  useLayoutEffect(() => {
    const pane = anchor.current?.closest(".ui-panes-detail");
    if (pane) pane.scrollTop = 0;
    if (selected && window.innerWidth > 820) {
      pane?.parentElement
        ?.querySelector(".td-row[aria-current=true]")
        ?.scrollIntoView({ block: "nearest" });
    }
    if (window.innerWidth <= 820) window.scrollTo(0, 0);
  }, [mode, project, ageBand, oldest, selected]);
  const label = project
    ? projects[project as keyof typeof projects]
    : "All projects";
  const waiting = bands[2]!.length;
  const high = reviews.filter(
    (i) => i.rating === "critical" || i.rating === "high",
  ).length;
  const notes = {
    decide: high + " suggested High or Critical",
    unblock:
      sections.unblock.filter(
        (i) => i.group === "unblock" && i.state === "paused",
      ).length +
      " paused · " +
      sections.unblock.filter(
        (i) => i.group === "unblock" && i.state === "failed",
      ).length +
      " failed",
    ready: limited ? "Some reports unavailable" : "In the last 7 days",
    running: "Checks in progress",
  };
  const summary = [
    label + " · " + new Date().toLocaleDateString("en-GB"),
    ...groups.map((g) => labels[g] + " — " + count(g) + " (" + notes[g] + ")"),
    ...(first
      ? [
          "Up next — " +
            projects[first.project] +
            " · " +
            first.title +
            (isReview(first)
              ? " (" +
                (first.rating ? "AI suggests " + first.rating : "unrated") +
                ", waiting " +
                age(first.hours) +
                ")"
              : ""),
        ]
      : []),
    ...(reviews.length
      ? ["Waiting for at least 7 days — " + waiting + " of " + reviews.length]
      : []),
    ...byProject.map(
      (p) =>
        p.name +
        " — " +
        p.rows.length +
        " awaiting review, oldest " +
        age(p.hours),
    ),
    ...sections.unblock.map(
      (i) => projects[i.project] + " — " + i.title + ". " + i.note,
    ),
    ...sections.ready.map(
      (i) => projects[i.project] + " — " + i.title + " report ready",
    ),
  ].join("\n");
  async function copyBrief() {
    try {
      await navigator.clipboard.writeText(summary);
      setCopy("ok");
    } catch {
      setCopy("manual");
    }
  }
  const order = (
    <select
      aria-label="Review order"
      value={oldest ? "oldest" : "priority"}
      onChange={(e) => update({ order: e.target.value })}
    >
      <option value="priority">Severity first</option>
      <option value="oldest">Oldest first</option>
    </select>
  );
  const scope = (
    <select
      aria-label="Project"
      value={project}
      onChange={(e) => focus(undefined, undefined, e.target.value)}
    >
      <option value="">All projects</option>
      {Object.entries(projects).map(([id, name]) => (
        <option value={id} key={id}>
          {name}
        </option>
      ))}
    </select>
  );
  const home = () => focus();
  const buttons = (rows: Entry[]) =>
    rows.map((i) => (
      <WorkRow
        key={i.key}
        current={selected === i}
        item={i}
        onClick={() => open(i.key)}
      />
    ));
  const sidebar = (
    <div className="td-side">
      <div className="td-tools">
        <div className="td-line">
          <h1>Inbox</h1>
          {order}
        </div>
        <label className="td-search">
          <Icon name="search" size={16} />
          <input
            type="search"
            aria-label="Search queue"
            value={search}
            onChange={(e) => find(e.target.value)}
            placeholder="Search queue…"
          />
        </label>
        <button
          className="td-link"
          aria-current={!grouped && !selected && !queue ? "page" : undefined}
          onClick={home}
        >
          <Icon name="catalog" size={16} />
          Today
          <Icon name="chevron-right" size={14} />
        </button>
        {(project || grouped) && (
          <button
            className="td-clear"
            onClick={() => focus(undefined, undefined, "")}
          >
            {[project && label, grouped && labels[grouped], buckets[ageBand]]
              .filter(Boolean)
              .join(" · ")}{" "}
            <Icon name="close" size={15} />
          </button>
        )}
      </div>
      {groups.map((g) => {
        const rows = shown.filter((i) => i.group === g);
        return rows.length > 0 ? (
          <section key={g} className="td-section">
            <div className="td-line">
              <strong data-kind={g}>
                {labels[g]}{" "}
                <small>
                  {rows.length}
                  {limited && g === "ready" && "+"}
                </small>
              </strong>
            </div>
            {buttons(rows)}
          </section>
        ) : null;
      })}
      {!shown.length && !loading && (
        <p className="td-message">
          {search
            ? "No matching items"
            : limited
              ? "Some items are unavailable."
              : "Your queue is clear."}
        </p>
      )}
    </div>
  );
  const work = (g: "unblock" | "ready" | "running") =>
    sections[g].length > 0 && (
      <section className="td-work" key={g}>
        <button className="td-section-title" onClick={() => focus(g)}>
          <Icon name={icons[g]} size={16} />
          {labels[g]}
          <small>{count(g)}</small>
          <Icon name="arrow-right" size={15} />
        </button>
        {sections[g].map((i) => (
          <button key={i.key} onClick={() => open(i.key)} className="td-task">
            <span>
              <strong>{i.title}</strong>
              <small>
                {projects[i.project]} · {age(i.hours)} ago
              </small>
            </span>
            {i.group === "unblock" ? (
              <b
                className="td-tag"
                data-rating={i.state === "paused" ? "medium" : "critical"}
              >
                {i.state === "paused" ? "Paused" : "Failed"}
              </b>
            ) : i.group === "running" ? (
              <b>{i.progress}/10</b>
            ) : (
              <Icon name="chevron-right" size={15} />
            )}
          </button>
        ))}
      </section>
    );
  const today = (
    <div className="td-main">
      <div className="td-line td-head">
        <div>
          <h1>Today</h1>
          <p>
            {new Date().toLocaleDateString("en-GB", {
              weekday: "long",
              day: "numeric",
              month: "long",
            })}
          </p>
        </div>
        <div className="td-controls">
          {scope}
          <button
            className="td-control td-mobile"
            onClick={() => update({ queue: "1" })}
          >
            <Icon name="list" size={15} />
            Queue
          </button>
          <button
            className="td-control"
            disabled={loading || !filtered.length}
            onClick={() => void copyBrief()}
          >
            <Icon name={copy === "ok" ? "check" : "copy"} size={15} />
            {copy === "ok" ? "Copied" : "Copy brief"}
          </button>
        </div>
      </div>
      {copy === "manual" && (
        <textarea
          aria-label="Select and copy the brief"
          readOnly
          value={summary}
          onFocus={(e) => e.target.select()}
        />
      )}
      {limited && (
        <p className="td-notice" role="status">
          Some report statuses are unavailable. The ready count is a lower
          bound.
        </p>
      )}
      {loading ? (
        <p className="td-message">Loading your inbox…</p>
      ) : !first ? (
        <div className="td-empty">
          <Icon name="check" size={30} />
          <h2>{limited ? "No items loaded" : "Your inbox is clear"}</h2>
          <p>
            {project
              ? "No work is listed for " + label + "."
              : "No decisions, blocked checks or recent results."}
          </p>
          {project && (
            <button
              className="td-control"
              onClick={() => focus(undefined, undefined, "")}
            >
              All projects
            </button>
          )}
        </div>
      ) : (
        <>
          <div className="td-metrics">
            {groups.map((g) => (
              <button
                key={g}
                onClick={() => focus(g)}
                disabled={!sections[g].length}
              >
                <span>
                  <Glyph group={g} />
                  {labels[g]}
                </span>
                <strong>{count(g)}</strong>
                <small>{notes[g]}</small>
              </button>
            ))}
          </div>
          <div className="td-focus">
            <div>
              <div className="td-kicker">
                <Icon name="bulb" size={16} />
                Up next{first.group === "decide" && <RatingTag item={first} />}
              </div>
              <h2>{first.title}</h2>
              <p>
                {projects[first.project]} ·{" "}
                {isReview(first)
                  ? "Waiting " +
                    age(first.hours) +
                    " · " +
                    (oldest ? "Oldest first" : "Severity first, then oldest")
                  : first.group === "unblock"
                    ? first.note
                    : age(first.hours) + " ago"}
              </p>
              <button className="td-primary" onClick={() => open(first.key)}>
                {isReview(first)
                  ? "Review issue"
                  : first.group === "ready"
                    ? "Read report"
                    : "Open check"}
                <Icon name="arrow-right" size={16} />
              </button>
            </div>
            {reviews.length > 0 && (
              <div className="td-age">
                <div className="td-line">
                  <h3>Time waiting for review</h3>
                  <span className="td-mobile">{order}</span>
                </div>
                {bands.map((band, n) => (
                  <button
                    key={n}
                    onClick={() => focus("decide", buckets[n])}
                    disabled={!band.length}
                  >
                    <span>{buckets[n]}</span>
                    <span className="td-track">
                      <i
                        style={{
                          width: (100 * band.length) / reviews.length + "%",
                        }}
                      />
                    </span>
                    <b>{band.length}</b>
                  </button>
                ))}
              </div>
            )}
          </div>
          <div className={reviews.length ? "td-columns" : "td-done"}>
            <div>
              {reviews.length > 0 ? (
                <section className="td-projects">
                  <div className="td-line">
                    <h2>Review by project</h2>
                    <button
                      onClick={() => focus("decide", buckets[2])}
                      disabled={!waiting}
                    >
                      {waiting} waiting 7+ days{" "}
                      <Icon name="arrow-right" size={14} />
                    </button>
                  </div>
                  <div className="td-table">
                    <div className="td-tr">
                      <span>Project</span>
                      <span>Review</span>
                      <span>AI suggestions</span>
                      <span>Oldest</span>
                    </div>
                    {byProject.map(({ id, name, rows, hours }) => (
                      <button
                        className="td-tr"
                        key={id}
                        onClick={() => focus("decide", undefined, id)}
                      >
                        <span>
                          <span className="td-icon" data-project={id}>
                            <Icon
                              name={
                                (
                                  {
                                    shop: "coins",
                                    billing: "reports",
                                    accounts: "user",
                                    delivery: "artifacts",
                                  } as Record<string, IconName>
                                )[id]!
                              }
                              size={16}
                            />
                          </span>
                          {name}
                        </span>
                        <b>{rows.length}</b>
                        <span
                          className="td-stack"
                          aria-label={levels
                            .map(
                              (r) =>
                                (r || "unrated") +
                                " " +
                                rows.filter((i) => i.rating === r).length,
                            )
                            .join(", ")}
                        >
                          {levels.map((r) => {
                            const total = rows.filter(
                              (i) => i.rating === r,
                            ).length;
                            return total > 0 ? (
                              <i
                                key={r}
                                title={(r || "Unrated") + " · " + total}
                                data-rating={r}
                                style={{ flex: total }}
                              />
                            ) : null;
                          })}
                        </span>
                        <span className={hours >= 168 ? "td-old" : ""}>
                          {age(hours)}
                        </span>
                        <Icon name="chevron-right" size={14} />
                      </button>
                    ))}
                    <div className="td-legend">
                      {levels.map((r) => (
                        <span key={r} data-rating={r}>
                          {r || "Unrated"}{" "}
                          <b>{reviews.filter((i) => i.rating === r).length}</b>
                        </span>
                      ))}
                    </div>
                  </div>
                </section>
              ) : null}
            </div>
            <div className="td-aside">
              {work("unblock")}
              {work("ready")}
              {work("running")}
            </div>
          </div>
        </>
      )}
    </div>
  );
  const subset = grouped && (
    <div className="td-main">
      <button className="td-back" onClick={home}>
        <Icon name="arrow-left" size={15} />
        Today
      </button>
      <div className="td-line td-head">
        <div>
          <h1>
            {labels[grouped]} · {ageBand >= 0 ? all.length : count(grouped)}
          </h1>
          <p>
            {label}
            {ageBand >= 0 ? " · " + buckets[ageBand] : ""}
          </p>
        </div>
        {grouped === "decide" && <span className="td-mobile">{order}</span>}
      </div>
      {limited && grouped === "ready" && (
        <p className="td-notice">Some report statuses are unavailable.</p>
      )}
      <div className="td-table">
        {all.map((i) => (
          <button key={i.key} className="td-result" onClick={() => open(i.key)}>
            <Glyph group={i.group} />
            <span>
              <strong>{i.title}</strong>
              <small>
                {projects[i.project]} · {age(i.hours)} ago
              </small>
              <span className="td-note">{i.note}</span>
            </span>
            {isReview(i) ? <RatingTag item={i} /> : null}
            <Icon name="chevron-right" size={15} />
          </button>
        ))}
        {all.length === 0 && <p className="td-message">No matching items.</p>}
      </div>
    </div>
  );
  return (
    <PaneLayout
      className="inbox-workspace td"
      listLabel="Inbox"
      detailLabel="Today and selected item"
      showDetail={!queue}
      list={sidebar}
      detail={
        <>
          <div ref={anchor} />
          {selected ? (
            <>
              <button className="td-back td-reader-back" onClick={() => open()}>
                <Icon name="arrow-left" size={14} />
                {query.has("origin")
                  ? "Queue"
                  : grouped
                    ? labels[grouped]
                    : "Today"}
              </button>
              {reader(selected, shown.includes(selected) ? shown : all, open)}
            </>
          ) : (
            subset || today
          )}
        </>
      }
    />
  );
}
