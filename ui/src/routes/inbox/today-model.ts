import { formatNumber, plural } from "../../app/format";
import { severityLabel } from "../../app/vocabulary";
import type { Rating } from "../issues/links";
import { isFindingSeverity } from "../projects/audits/finding-options";
import type { InboxData } from "./data";
import {
  inboxSearch,
  runTime,
  type InboxRow,
  type InboxSectionId,
  type InboxRowOf,
} from "./model";
import { checkTypeLabel, excerpt, gapsTitle } from "./present";

export const groups: InboxSectionId[] = [
  "decide",
  "unblock",
  "ready",
  "running",
];
export const groupNames = {
  decide: "Needs review",
  unblock: "Blocked",
  ready: "Ready",
  running: "Running",
};
export const bands = ["Under 24h", "1–6 days", "7+ days"];
export const levels: Rating[] = [
  "critical",
  "high",
  "medium",
  "low",
  "informational",
  "unset",
];
export type Scope = {
  project: string;
  group: InboxSectionId | undefined;
  band: number;
  oldest: boolean;
  query: string;
  queue: boolean;
};
export function readScope(params: URLSearchParams): Scope {
  const group = groups.find((key) => params.get("group") === key);
  return {
    group,
    project: params.get("project") ?? "",
    oldest: params.get("order") === "oldest",
    band:
      group === "decide" ? bands.findIndex((a) => a === params.get("age")) : -1,
    query: params.get("q") ?? "",
    queue: params.get("queue") === "1",
  };
}
export function scopedSearch(scope: Scope, row?: InboxRow): string {
  const filters = new URLSearchParams();
  if (scope.project) filters.set("project", scope.project);
  if (scope.group) filters.set("group", scope.group);
  const band = bands[scope.band];
  if (scope.group === "decide" && band) filters.set("age", band);
  if (scope.oldest) filters.set("order", "oldest");
  if (scope.query) filters.set("q", scope.query);
  if (scope.queue) filters.set("queue", "1");
  const item = row ? inboxSearch(row.ref) : "";
  return filters.size ? item + (item ? "&" : "?") + filters.toString() : item;
}
function projectOf(row: InboxRow) {
  switch (row.type) {
    case "issue":
      return row.issue.project.projectId;
    case "check":
      return row.check.project.projectId;
    case "report":
      return row.report.project.projectId;
    case "run":
      return row.run.projectId;
  }
}
export function projectLabel(row: InboxRow, names: Map<string, string>) {
  if (row.type === "run")
    return row.run.projectId
      ? (names.get(row.run.projectId) ?? row.projectName ?? "Unknown project")
      : "Standalone Run";
  return row.type === "issue"
    ? row.issue.project.name
    : row.type === "report"
      ? row.report.project.name
      : row.check.project.name;
}
export function rowTitle(row: InboxRow) {
  switch (row.type) {
    case "issue":
      return row.issue.finding.title;
    case "run":
      return row.run.workflow;
    case "report":
      return (
        row.report.audit.scope.objective?.trim() ||
        checkTypeLabel(row.report.audit) + " report"
      );
    case "check":
      return (
        row.check.audit.scope.objective?.trim() ||
        checkTypeLabel(row.check.audit)
      );
  }
}
export function rowTime(row: InboxRow) {
  switch (row.type) {
    case "issue":
      return row.issue.finding.createdAt;
    case "run":
      return runTime(row.run);
    case "report":
      return row.report.audit.finishedAt ?? row.report.audit.updatedAt;
    case "check": {
      const a = row.check.audit;
      return row.reason === "paused"
        ? (a.pausedAt ?? a.updatedAt)
        : (a.finishedAt ?? a.updatedAt);
    }
  }
}
export function rowStatus(row: InboxRow) {
  if (row.type === "report") return "Report";
  if (row.type === "issue") return "Needs review";
  switch (row.reason) {
    case "paused":
      return "Paused";
    case "failed":
      return "Failed";
    case "answer":
      return "Needs answer";
    case "model":
      return "Retrying automatically";
    case "gaps":
      return gapsTitle(row.workspace?.gaps ?? 0);
    case "running":
      return row.workspace?.totalTasks
        ? row.workspace.completedTasks + "/" + row.workspace.totalTasks
        : "Running";
    case "finished":
      return row.type === "check" ? "Finished check" : "Finished Run";
  }
}
function waited(row: InboxRow, now: number) {
  return Math.max(0, now - Date.parse(rowTime(row)));
}
export function age(ms: number) {
  if (!Number.isFinite(ms)) return "Unknown";
  if (ms < 60000) return "<1m";
  if (ms < 3600000) return Math.floor(ms / 60000) + "m";
  if (ms < 86400000) return Math.floor(ms / 3600000) + "h";
  return Math.floor(ms / 86400000) + "d";
}
function bandOf(row: InboxRow, now: number) {
  const elapsed = waited(row, now);
  return !Number.isFinite(elapsed)
    ? -1
    : elapsed < 86400000
      ? 0
      : elapsed < 7 * 86400000
        ? 1
        : 2;
}
export function suggestion(row: InboxRowOf<"issue">) {
  const rating = row.issue.finding.severitySuggestion;
  return rating && isFindingSeverity(rating) ? rating : "unset";
}
export function ratingText(rating: Rating) {
  return rating === "unset" ? "Unrated" : severityLabel(rating);
}
function priority(
  a: InboxRowOf<"issue">,
  b: InboxRowOf<"issue">,
  oldest: boolean,
) {
  return (
    (!oldest &&
      levels.indexOf(suggestion(a)) - levels.indexOf(suggestion(b))) ||
    Date.parse(rowTime(a)) - Date.parse(rowTime(b)) ||
    a.key.localeCompare(b.key)
  );
}

/** Scope before projecting the list, reader navigation, and summary. A check can
 * appear in both Blocked and Running while its remaining tasks are active. */
export function projectQueue(data: InboxData, scope: Scope) {
  const { model, now, projectNames } = data;
  const q = scope.query.trim().toLowerCase();
  function include(row: InboxRow) {
    if (scope.group && scope.group !== row.section) return false;
    if (scope.project && scope.project !== projectOf(row)) return false;
    if (scope.band >= 0 && bandOf(row, now) !== scope.band) return false;
    return (
      !q ||
      [rowTitle(row), projectLabel(row, projectNames), rowStatus(row)].some(
        (value) => value.toLowerCase().includes(q),
      )
    );
  }
  const reviews = model.decide
    .filter((r): r is InboxRowOf<"issue"> => r.type === "issue" && include(r))
    .sort((a, b) => priority(a, b, scope.oldest));
  const questions = model.decide.filter(
    (r): r is InboxRowOf<"run"> =>
      r.type === "run" && scope.band < 0 && include(r),
  );
  const decide = [...questions, ...reviews];
  const unblock = model.unblock.filter(include);
  const ready = model.ready.filter(include);
  const running = model.running.filter(include);
  const order = [...decide, ...unblock, ...ready, ...running];
  const active =
    data.activeRuns.data?.items.filter(
      (run) =>
        !run.awaiting_input &&
        !scope.query &&
        (!scope.project || run.projectId === scope.project),
    ) ?? [];
  const limited = {
    decide: data.limited.decide || data.summary.truncated,
    ready:
      data.limited.ready ||
      model.hiddenReports > 0 ||
      model.hiddenFinishedChecks > 0 ||
      data.succeededRuns.recent.hidden > 0,
    unblock:
      data.limited.unblock ||
      model.hiddenWaiting > 0 ||
      data.failedRuns.recent.hidden > 0,
    running: data.limited.running,
  };
  const scoped = {
    ...model,
    questions,
    reviews,
    decide,
    unblock,
    ready,
    running,
    order,
  };
  return { ...data, model: scoped, limited, scope, active };
}
export type QueueView = ReturnType<typeof projectQueue>;
export function partial(data: QueueView, g: InboxSectionId) {
  return (
    data.limited[g] ||
    data.unavailable[g] ||
    (g === "decide" && data.summary.partial)
  );
}
export function count(data: QueueView, g: InboxSectionId) {
  const size = data.model[g].length;
  if (!size && data.pending[g]) return "…";
  return partial(data, g) || data.pending[g]
    ? size
      ? formatNumber(size) + "+"
      : "—"
    : formatNumber(size);
}
type Distribution = Map<Rating, number>;
type ProjectReview = {
  id: string;
  name: string;
  oldest: number;
  count: number;
  ratings: Distribution;
};
/** One pass over loaded canonical issues, without reading any individual issue. */
function reviewStats({ model, now }: QueueView) {
  const projects = new Map<string, ProjectReview>(),
    ratings: Distribution = new Map();
  const buckets = bands.map(() => 0);
  for (const row of model.reviews) {
    const { projectId: id, name } = row.issue.project;
    const project = projects.get(id) ?? {
      id,
      name,
      oldest: 0,
      count: 0,
      ratings: new Map<Rating, number>(),
    };
    project.count++;
    const ms = waited(row, now);
    if (Number.isFinite(ms)) project.oldest = Math.max(project.oldest, ms);
    const n = bandOf(row, now);
    if (n >= 0) buckets[n] = (buckets[n] ?? 0) + 1;
    const level = suggestion(row);
    for (const map of [ratings, project.ratings])
      map.set(level, (map.get(level) ?? 0) + 1);
    projects.set(id, project);
  }
  return {
    projects: [...projects.values()].sort(
      (a, b) =>
        b.count - a.count ||
        b.oldest - a.oldest ||
        a.name.localeCompare(b.name),
    ),
    ratings,
    buckets,
    high: (ratings.get("critical") ?? 0) + (ratings.get("high") ?? 0),
  };
}
export function dailySummary(data: QueueView) {
  const stats = reviewStats(data);
  const { model, scope } = data;
  const reports = model.ready.filter((r) => r.type === "report").length;
  const labels = {
    ...groupNames,
    ready:
      reports && reports === model.ready.length ? "Reports ready" : "Ready",
  };
  const paused = model.unblock.filter(
    (r) => r.type === "check" && r.reason === "paused",
  ).length;
  const failed = model.unblock.filter(
    (r) => r.type !== "issue" && r.type !== "report" && r.reason === "failed",
  ).length;
  const remaining = model.unblock.length - paused - failed;
  const notes = {
    decide: model.questions.length
      ? plural(model.questions.length, "Run question") +
        " · " +
        plural(model.reviews.length, "issue")
      : stats.high + " suggested High or Critical",
    unblock: remaining
      ? failed + " failed · " + (paused + remaining) + " need attention"
      : paused + " paused · " + failed + " failed",
    ready:
      reports === model.ready.length
        ? "In the last 7 days"
        : plural(reports, "report") +
          " · " +
          plural(model.ready.length - reports, "other result"),
    running: "Checks in progress",
  };
  const first = model.order[0];
  const limited = groups.filter((g) => partial(data, g) || data.pending[g]);
  for (const g of limited) {
    if (!model[g].length)
      notes[g] = data.pending[g] ? "Loading…" : "Count unavailable";
  }
  const message = limited.length
    ? "Incomplete counts for " +
      limited.map((g) => labels[g]).join(", ") +
      ". Only loaded items are shown."
    : "";
  function brief() {
    const lines = [
      (scope.project
        ? (data.projectNames.get(scope.project) ?? "Selected project")
        : "All projects") +
        " · " +
        new Date(data.now).toLocaleDateString("en-GB"),
      scope.query && "Search — " + scope.query,
      message,
      ...groups.map(
        (g) => labels[g] + " — " + count(data, g) + " (" + notes[g] + ")",
      ),
    ];
    if (first)
      lines.push(
        "Up next — " +
          projectLabel(first, data.projectNames) +
          " · " +
          excerpt(rowTitle(first), 160) +
          (first.type === "issue"
            ? " (" +
              (suggestion(first) === "unset"
                ? "Unrated"
                : "AI suggests " + ratingText(suggestion(first))) +
              ", waiting " +
              age(waited(first, data.now)) +
              ")"
            : ""),
      );
    if (model.reviews.length)
      lines.push(
        "Waiting for at least 7 days — " +
          stats.buckets[2] +
          " of " +
          model.reviews.length,
      );
    for (const p of stats.projects.slice(0, 10))
      lines.push(
        p.name + " — " + p.count + " awaiting review, oldest " + age(p.oldest),
      );
    for (const section of [model.unblock, model.ready])
      for (const row of section.slice(0, 5))
        lines.push(
          projectLabel(row, data.projectNames) +
            " — " +
            excerpt(rowTitle(row), 160) +
            " · " +
            rowStatus(row),
        );
    if (
      stats.projects.length > 10 ||
      model.unblock.length > 5 ||
      model.ready.length > 5
    )
      lines.push(
        "Showing the first 10 review projects and up to 5 entries per other section.",
      );
    return lines.filter(Boolean).join("\n");
  }
  return { labels, notes, stats, message, first, brief };
}
