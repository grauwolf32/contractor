import { useMemo } from "react";
import {
  useAllPossibleIssues,
  useAllChecks,
  type CrossProjectIssue,
  type CrossProjectError,
  type CrossProjectCheck,
} from "../../api/cross-project";
import { WORKING_AUDIT_STATES } from "../../api/states";
import { FINDING_STATES } from "../projects/audits/finding-options";
import {
  matchesIssueFilters,
  type IssueFilters,
  type StateFilter,
} from "./links";
import { visibleIssues, type IssueListView } from "./list-view";
export interface IssueList {
  issues: CrossProjectIssue[];
  review: CrossProjectIssue[];
  reviewed: CrossProjectIssue[];
  counts: Readonly<Record<StateFilter, number>>;
  pending: boolean;
  partial: boolean;
  error: Error | null;
  errors: CrossProjectError[];
  truncated: boolean;
  checks: CrossProjectCheck[];
  running: CrossProjectCheck[];
  refetch: () => Promise<void>;
}
/** One bounded canonical list; counts and sorting describe only loaded rows. */
export function useIssueList(
  filters: IssueFilters,
  view: IssueListView,
): IssueList {
  const read = useAllPossibleIssues(
    filters.severity === undefined ? {} : { severities: [filters.severity] },
  );
  const checks = useAllChecks({ states: WORKING_AUDIT_STATES });
  return useMemo(() => {
    const scoped = visibleIssues(
      read.issues.filter(
        (issue) =>
          filters.project === undefined ||
          issue.project.projectId === filters.project,
      ),
      view,
      filters.state === "reviewed" || filters.state === "needs-review",
    );
    const counts = {} as Record<StateFilter, number>;
    const group = (state: StateFilter) =>
      scoped.filter(({ finding }) =>
        matchesIssueFilters(finding, { state, severity: filters.severity }),
      );
    const review = group("needs-review");
    const reviewed = group("reviewed");
    for (const state of [
      ...FINDING_STATES,
      "unassessed",
      "info-only",
      "all",
    ] as StateFilter[])
      counts[state] = group(state).length;
    counts["needs-review"] = review.length;
    counts.reviewed = reviewed.length;
    return {
      review,
      reviewed,
      issues: scoped.filter(({ finding }) =>
        matchesIssueFilters(finding, filters),
      ),
      counts,
      pending: read.isPending,
      partial: read.partial || read.truncated,
      error: read.error,
      errors: read.errors,
      truncated: read.truncated,
      checks: checks.checks,
      running: checks.checks.filter(
        (check) =>
          filters.project === undefined ||
          check.project.projectId === filters.project,
      ),
      refetch: async () => {
        await Promise.all([read.refetch(), checks.refetch()]);
      },
    };
  }, [read, checks, filters, view]);
}
