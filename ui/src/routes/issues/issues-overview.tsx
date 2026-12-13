import { useEffect, useState } from "react";
import type { To } from "react-router";
import type { CrossProjectIssue } from "../../api/cross-project";
import { plural } from "../../app/format";
import { findingStateLabel, severityLabel } from "../../app/vocabulary";
import { Overview } from "../../widgets/portfolio/overview";
import type { IssueFilters } from "./links";
import { reviewPriority } from "./list-view";
import { ratingLabel, ratings, ratingBadge } from "./ratings";
import { RatingPanel } from "./rating-panel";
import type { IssueList } from "./data";

const day = 86400000;

export function IssuesOverview({
  list,
  filters,
  query,
  project,
  issueTo,
  onChange,
}: {
  list: IssueList;
  filters: IssueFilters;
  query: string;
  project: string | undefined;
  issueTo: (row: CrossProjectIssue) => To;
  onChange: (change: Partial<IssueFilters>) => void;
}) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 60000);
    return () => window.clearInterval(timer);
  }, []);
  const { counts, issues, partial } = list;
  const older = list.review.filter(
    ({ finding }) => now - Date.parse(finding.createdAt) >= 7 * day,
  ).length;
  const scope = [
    project ?? "All projects",
    filters.severity && severityLabel(filters.severity) + " severity",
    query.trim() && "“" + query.trim() + "”",
  ]
    .filter(Boolean)
    .join(" · ");

  const groups = [
    ratings("needs-review", list.review, partial),
    ratings("reviewed", list.reviewed, partial),
  ];
  const max = Math.max(1, ...groups.flatMap((g) => g.rows.map((r) => r.count)));
  const filter =
    filters.state === "reviewed"
      ? "Human review"
      : filters.state === "all"
        ? "All issues"
        : filters.state === "unassessed"
          ? "Not assessed"
          : filters.state === "needs-review"
            ? "Needs review"
            : filters.state === "proposed"
              ? "Reopened"
              : findingStateLabel(filters.state).label;
  const ordered = [...issues].sort(
    (a, b) =>
      reviewPriority(b) - reviewPriority(a) ||
      Date.parse(a.finding.createdAt) - Date.parse(b.finding.createdAt),
  );
  const select = (state: IssueFilters["state"]) => ({
    pressed: state === filters.state,
    value: counts[state],
    onClick: () => onChange({ state: filters.state === state ? "all" : state }),
  });
  return (
    <Overview
      title="Issues overview"
      scope={scope}
      pending={list.pending}
      partial={partial}
      retry={list.refetch}
      filter={
        filters.rating ? filter + " · " + ratingLabel(filters.rating) : filter
      }
      tiles={[
        {
          ...select("needs-review"),
          heading: "Needs review",
          caption: partial ? "Awaiting a decision" : older + " aged 7+ days",
          icon: "issues",
          tone: "amber",
        },
        {
          ...select("needs-evidence"),
          heading: "Needs evidence",
          caption: "More context needed",
          icon: "history",
          tone: "blue",
        },
        {
          ...select("confirmed"),
          heading: "Confirmed",
          caption: "Analyst decisions",
          icon: "check",
          tone: "green",
        },
        {
          ...select("all"),
          heading: "All issues",
          caption: partial
            ? "All loaded states"
            : plural(counts.duplicate, "duplicate"),
          icon: "list",
          tone: "blue",
        },
      ]}
      project={filters.project !== undefined}
      onProject={(id) => onChange({ project: id })}
      breakdown={{
        panels: (
          <div className="issues-comparison">
            {groups.map((group) => (
              <RatingPanel
                key={group.state}
                max={max}
                group={group}
                filters={filters}
                change={onChange}
              />
            ))}
          </div>
        ),
        lines: groups.map((g) => g.brief),
      }}
      feed="Highest severity first"
      timeLabel="Created"
      rows={ordered.map((row) => ({
        key: row.project.projectId + "/" + row.finding.findingId,
        project: row.project,
        title: row.finding.title,
        time: row.finding.createdAt,
        context: findingStateLabel(row.finding.state).label,
        status: ratingBadge(row),
        to: issueTo(row),
      }))}
    />
  );
}
