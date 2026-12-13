import type { IconName } from "../../app/icon";
import {
  findingNeedsReview,
  type ProjectFindingSummary,
  type Audit,
} from "../../api/audits";
import { formatNumber } from "../../app/format";
import { auditProfileLabel } from "../../modules/checks/labels";
import { shortenId } from "../../ui";

export type Category = "all" | "pending" | "confirmed" | "gaps";
export const categories: {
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

export interface Report {
  id: string;
  name: string;
  project: string;
  projectName: string;
  date: string;
  gaps: number | undefined;
  issues: readonly ProjectFindingSummary[];
  incomplete: boolean;
  loading: boolean;
}

export function reportTitle(audit: Audit) {
  return (
    audit.scope.objective?.trim() ||
    auditProfileLabel(audit) + " · " + shortenId(audit.auditId)
  );
}
const shortDate = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
});
const fullDate = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  year: "numeric",
});
export function dateOf(row: Pick<Report, "date">, full = false) {
  const date = new Date(row.date);
  return Number.isFinite(date.valueOf())
    ? (full ? fullDate : shortDate).format(date)
    : "Unknown date";
}

export function periodFor(now: Date, days: 7 | 30 | null) {
  if (!days) return { since: undefined, title: "All dates" };
  const from = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate() - days + 1,
  );
  return {
    since: from.getTime(),
    title:
      (from.getFullYear() === now.getFullYear() ? shortDate : fullDate).format(
        from,
      ) +
      " – " +
      fullDate.format(now),
  };
}
export function plural(n: number, noun: string) {
  return formatNumber(n) + " " + noun + (n === 1 ? "" : "s");
}

// A decision belongs to a canonical project issue even when several checks cite it.
// Prefer its newest revision if an annotation changed between the reads.
export function totals(rows: readonly Report[]) {
  const seen = new Map<string, ProjectFindingSummary>();
  let gaps = 0;
  for (const row of rows) {
    gaps += row.gaps ?? 0;
    for (const issue of row.issues) {
      const key = row.project + "/" + issue.findingId;
      const previous = seen.get(key);
      if (!previous || previous.revision < issue.revision) seen.set(key, issue);
    }
  }
  const ratings = {
    critical: 0,
    high: 0,
    medium: 0,
    low: 0,
    informational: 0,
    unrated: 0,
  };
  let pending = 0,
    confirmed = 0;
  for (const issue of seen.values()) {
    if (findingNeedsReview(issue)) pending++;
    else if (
      issue.analystVerdict === "true_positive" &&
      issue.state === "confirmed" &&
      !issue.duplicateTargetId
    ) {
      confirmed++;
      ratings[issue.analystSeverity ?? "unrated"]++;
    }
  }
  return {
    all: rows.length,
    projects: new Set(rows.map((r) => r.project)).size,
    missing: rows.filter((r) => r.incomplete || r.gaps === undefined).length,
    incomplete: rows.some((r) => r.incomplete),
    gapsUnknown: rows.some((r) => r.gaps === undefined),
    loading: rows.some((r) => r.loading),
    pending,
    confirmed,
    gaps,
    high: ratings.critical + ratings.high,
    severity: Object.entries(ratings)
      .filter(
        ([level, n]) => n || !["informational", "unrated"].includes(level),
      )
      .map(([level, count]) => ({
        label:
          level === "informational"
            ? "Info"
            : level[0]!.toUpperCase() + level.slice(1),
        count,
      })),
  };
}
export type Totals = ReturnType<typeof totals>;
export function count(n: number, t: Totals, metric: Category = "confirmed") {
  if (metric === "all") return formatNumber(n);
  if (t.loading) return "…";
  if (metric === "gaps" ? t.gapsUnknown : t.incomplete)
    return n ? formatNumber(n) + "+" : "—";
  return formatNumber(n);
}
export function rank(rows: readonly Report[]) {
  const map = new Map<string, Report[]>();
  for (const row of rows) {
    const list = map.get(row.project) ?? [];
    list.push(row);
    map.set(row.project, list);
  }
  return [...map.entries()]
    .map(([key, list]) => ({
      key,
      list,
      title: list[0]!.projectName,
      total: totals(list),
    }))
    .sort(
      (a, b) =>
        b.total.pending - a.total.pending ||
        b.total.confirmed - a.total.confirmed ||
        Date.parse(b.list[0]!.date) - Date.parse(a.list[0]!.date),
    );
}

export function narrative(t: Totals, groups: ReturnType<typeof rank>) {
  if (t.loading) return "Loading review decisions and coverage…";
  if (!t.all) return "No ready reports in this selection.";
  const first = groups[0]!;
  if (t.incomplete)
    return "Review data is incomplete. Only available analyst decisions are included.";
  const top = groups.slice(0, 2);
  const together = top.reduce((n, p) => n + p.total.pending, 0);
  const high = top.reduce((n, p) => n + p.total.high, 0);
  const names = top.map((p) => p.title).join(" and ");
  if (
    groups.length > 1 &&
    t.pending &&
    top[1]!.total.pending &&
    t.high &&
    high === t.high
  )
    return (
      names +
      " have " +
      together +
      " of " +
      plural(t.pending, "pending decision") +
      " and " +
      (high === 1 ? "the only" : "all " + formatNumber(high)) +
      " confirmed " +
      (t.severity[0]!.count ? "High or Critical" : "high-severity") +
      " " +
      (high === 1 ? "issue." : "issues.")
    );
  const intro = t.pending
    ? first.title +
      " has " +
      (groups.length > 1 ? formatNumber(first.total.pending) + " of " : "") +
      plural(t.pending, "pending decision") +
      "."
    : "No decisions are pending in these reports.";
  const detail = t.high
    ? plural(t.high, "confirmed issue") +
      (t.high === 1 ? " is" : " are") +
      " rated High or Critical."
    : t.gaps
      ? plural(t.gaps, "coverage gap") +
        (t.gaps === 1 ? " is" : " are") +
        " recorded."
      : t.gapsUnknown
        ? "Coverage data is incomplete."
        : plural(t.confirmed, "confirmed issue") + " in this selection.";
  return intro + " " + detail;
}

export function notice(t: Totals) {
  if (!t.missing || t.loading) return "";
  return (
    "Incomplete data for " +
    t.missing +
    " of " +
    plural(t.all, "report") +
    ". Counts with + are minimums. A dash means unknown."
  );
}
