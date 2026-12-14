import type { AllChecks, CrossProjectCheck } from "../../api/cross-project";
import { formatElapsed, plural } from "../../app/format";
import { checkStateLabel } from "../../app/vocabulary";
import { auditProfileLabel } from "../../modules/checks/labels";
import {
  CHECK_FILTERS,
  type CheckFilter,
} from "../../modules/checks/list-filter";
import { Overview } from "../../widgets/portfolio/overview";
import { timeBuckets, type Segment } from "../../widgets/portfolio/series";

function duration({ audit }: CrossProjectCheck) {
  return audit.startedAt && audit.finishedAt
    ? Date.parse(audit.finishedAt) - Date.parse(audit.startedAt)
    : NaN;
}
function finishTime(checks: CrossProjectCheck[]) {
  const finished = checks.filter(({ audit }) => audit.state === "completed");
  const times = finished
    .map(duration)
    .filter((v) => v >= 0)
    .sort((a, b) => a - b);
  const mid = Math.floor(times.length / 2);
  const upper = times[mid];
  if (upper === undefined) return "No timing data";
  const median =
    times.length % 2 === 1 ? upper : ((times[mid - 1] ?? upper) + upper) / 2;
  return (
    "Median " +
    formatElapsed(median) +
    (times.length < finished.length ? " (" + times.length + " timed)" : "")
  );
}

function breakdown(rows: CrossProjectCheck[]) {
  const segments = new Map<string, Segment>();
  for (const { audit } of rows) {
    const item = segments.get(audit.state);
    if (item) item.count++;
    else {
      const { label, tone } = checkStateLabel(audit.state);
      const color =
        tone === "done"
          ? "success"
          : tone === "warning"
            ? "warning"
            : tone === "blocked"
              ? "danger"
              : tone === "progress"
                ? "info"
                : "muted";
      segments.set(audit.state, { label, color, count: 1 });
    }
  }
  return [...segments.values()].sort(
    (a, b) => b.count - a.count || a.label.localeCompare(b.label),
  );
}

export function ChecksOverview({
  checks,
  inProject,
  rows,
  counts,
  filter,
  project,
  href,
  onFilter,
  onProject,
}: {
  checks: AllChecks;
  inProject: CrossProjectCheck[];
  rows: CrossProjectCheck[];
  counts: Record<CheckFilter, number>;
  filter: CheckFilter;
  project: string | undefined;
  href: (id: string) => string;
  onFilter: (filter: CheckFilter) => void;
  onProject: (id: string | undefined) => void;
}) {
  const partial = checks.partial || checks.truncated;
  const select = (state: CheckFilter) => ({
    pressed: state === filter,
    value: counts[state],
    onClick: () => onFilter(filter === state ? "all" : state),
  });
  const numberIn = (state: "paused" | "failed") =>
    inProject.filter(({ audit }) => audit.state === state).length;
  return (
    <Overview
      title="Checks overview"
      scope={project ?? "All projects"}
      pending={checks.isPending}
      partial={partial}
      retry={checks.refetch}
      filter={
        filter === "all"
          ? "All checks"
          : (CHECK_FILTERS.find((option) => option.value === filter)?.label ??
            filter)
      }
      tiles={[
        {
          ...select("running"),
          heading: "In progress",
          caption: partial
            ? "Including paused"
            : numberIn("paused") + " paused",
          icon: "play",
          tone: "blue",
        },
        {
          ...select("finished"),
          heading: "Finished",
          caption: finishTime(inProject),
          icon: "check",
          tone: "green",
        },
        {
          ...select("stopped"),
          heading: "Stopped / failed",
          caption:
            counts.stopped -
            numberIn("failed") +
            " stopped · " +
            numberIn("failed") +
            " failed" +
            (partial ? " shown" : ""),
          icon: "stop",
          tone: numberIn("failed") ? "rose" : "blue",
        },
        {
          ...select("all"),
          heading: "All checks",
          caption: partial
            ? "Including drafts"
            : plural(counts.drafts, "draft"),
          icon: "checks",
          tone: "blue",
        },
      ]}
      project={project !== undefined}
      onProject={onProject}
      breakdown={{
        chart: filter === "finished" ? "Time to finish" : "Check status",
        segments:
          filter === "finished"
            ? timeBuckets(
                rows.map((row) => duration(row) / 60000),
                [
                  [15, "Under 15 min"],
                  [60, "15–59 min"],
                  [240, "1 to <4 hours"],
                  [Infinity, "4+ hours"],
                ],
              )
            : breakdown(rows),
      }}
      feed="Recent activity"
      timeLabel="Updated"
      rows={rows.map(({ project, audit }) => ({
        key: audit.auditId,
        project,
        title: audit.scope.objective?.trim() || auditProfileLabel(audit),
        time: audit.updatedAt,
        status: checkStateLabel(audit.state),
        to: href(audit.auditId),
      }))}
    />
  );
}
