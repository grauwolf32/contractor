/**
 * URLs of the Issues destination (.local/docs/design/ui/v3b-build-contract.md §5):
 * `/issues?state=<finding state>&project=<projectId>&severity=<…>` filters
 * the list, and the selected possible issue is the path
 * `/issues/:projectId/:findingId`.
 */
import { findingNeedsReview, findingSeverity } from "../../api/audits";
import type {
  ProjectFinding,
  FindingSeverity,
  FindingState,
} from "../../api/audits";
import { findingStateLabel } from "../../app/vocabulary";
import {
  isFindingSeverity,
  isFindingState,
} from "../projects/audits/finding-options";

/** Review groups and local filters do not change the stored finding state. */
export type ReviewGroup = "needs-review" | "reviewed";
export type StateFilter =
  FindingState | ReviewGroup | "unassessed" | "info-only" | "all";

export function issueFilterLabel(state: StateFilter): string {
  switch (state) {
    case "all":
      return "All issues";
    case "needs-review":
      return "Needs review";
    case "reviewed":
      return "Human review";
    case "unassessed":
      return "Not assessed";
    case "info-only":
      return "Informational (unreviewed)";
    case "proposed":
      return "Reopened";
    default:
      return findingStateLabel(state).label;
  }
}

export type Rating = FindingSeverity | "unset";
type Assessment = Pick<
  ProjectFinding,
  "state" | "analystVerdict" | "analystSeverity" | "claim"
> & { severitySuggestion?: string };

export function humanReviewed(finding: Assessment) {
  return (
    finding.analystVerdict !== null &&
    finding.analystVerdict !== "reopen" &&
    finding.state !== "proposed"
  );
}

/** Never substitute an AI suggestion for an analyst's missing rating. */
export function reviewRating(finding: Assessment): Rating {
  const value = humanReviewed(finding)
    ? finding.analystSeverity
    : (finding.severitySuggestion ?? finding.claim?.severity_suggestion);
  return value && isFindingSeverity(value) ? value : "unset";
}

export interface IssueFilters {
  /** Default "needs-review" (unassessed or reopened); "all" lists every state. */
  state: StateFilter;
  rating?: Rating | undefined;
  /** One project's possible issues; undefined for every project. */
  project?: string | undefined;
  /** Analyst severity when assessed, otherwise the producer suggestion. */
  severity?: FindingSeverity | undefined;
}

/** The state the list shows without a `state` parameter. */
const DEFAULT_STATE: StateFilter = "needs-review";

/** Filters from the list's query string; unknown values fall back. */
export function readIssueFilters(params: URLSearchParams): IssueFilters {
  const state = params.get("state");
  const project = params.get("project");
  const severity = params.get("severity");
  const rating = params.get("rating");
  return {
    state:
      state === "all" ||
      state === "reviewed" ||
      state === "unassessed" ||
      state === "info-only" ||
      state === "needs-review"
        ? state
        : state !== null && isFindingState(state)
          ? state
          : DEFAULT_STATE,
    ...((state === null || state === "needs-review" || state === "reviewed") &&
    rating !== null &&
    (rating === "unset" || isFindingSeverity(rating))
      ? { rating }
      : {}),
    project: project === null || project === "" ? undefined : project,
    severity:
      severity !== null && isFindingSeverity(severity) ? severity : undefined,
  };
}

/** The query string of the filters ("" or "?…"); the default state is left out. */
export function issueSearch(filters: IssueFilters): string {
  const params = new URLSearchParams();
  if (filters.state !== DEFAULT_STATE) params.set("state", filters.state);
  if (filters.project !== undefined) params.set("project", filters.project);
  if (filters.severity !== undefined) params.set("severity", filters.severity);
  if (
    filters.rating &&
    (filters.state === "needs-review" || filters.state === "reviewed")
  )
    params.set("rating", filters.rating);
  const text = params.toString();
  return text === "" ? "" : `?${text}`;
}

/** Path of one possible issue on the Issues destination. */
export function issuePath(projectId: string, findingId: string): string {
  return `/issues/${encodeURIComponent(projectId)}/${encodeURIComponent(findingId)}`;
}

/** A possible issue on the Issues destination with the list's filters. */
export function issueHref(
  finding: Pick<ProjectFinding, "projectId" | "findingId">,
  filters: IssueFilters,
): string {
  return `${issuePath(finding.projectId, finding.findingId)}${issueSearch(filters)}`;
}

/** True when a possible issue still belongs in a list with these filters. */
export function matchesIssueFilters(
  finding: Assessment,
  filters: IssueFilters,
): boolean {
  return (
    (filters.rating === undefined ||
      reviewRating(finding) === filters.rating) &&
    (filters.state === "all" ||
      (filters.state === "reviewed" && humanReviewed(finding)) ||
      (filters.state === "info-only" &&
        !humanReviewed(finding) &&
        findingSeverity(finding) === "informational") ||
      (filters.state === "needs-review" && findingNeedsReview(finding)) ||
      (filters.state === "unassessed"
        ? finding.state === null
        : finding.state === filters.state)) &&
    (filters.severity === undefined ||
      findingSeverity(finding) === filters.severity)
  );
}
