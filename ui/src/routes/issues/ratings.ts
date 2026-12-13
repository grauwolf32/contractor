import type { CrossProjectIssue } from "../../api/cross-project";
import { severityLabel, type VocabularyLabel } from "../../app/vocabulary";
import { loadedCount } from "../../widgets/portfolio/series";
import { FINDING_SEVERITIES } from "../projects/audits/finding-options";
import {
  reviewRating,
  humanReviewed,
  type Rating,
  type ReviewGroup,
} from "./links";

const levels: Rating[] = [...FINDING_SEVERITIES, "unset"];

export function ratingLabel(level: Rating) {
  return severityLabel(level === "unset" ? null : level);
}

export function ratings(
  state: ReviewGroup,
  entries: CrossProjectIssue[],
  partial: boolean,
) {
  const human = state === "reviewed";
  const title = human ? "Human review" : "AI suggested severity";
  const counts = new Map<Rating, number>();
  for (const { finding } of entries) {
    const value = reviewRating(finding);
    counts.set(value, (counts.get(value) ?? 0) + 1);
  }
  const rows = levels.map((level) => ({
    level,
    label: ratingLabel(level),
    count: counts.get(level) ?? 0,
  }));
  const total = loadedCount(entries.length, partial);
  return {
    state,
    title,
    human,
    rows,
    partial,
    total,
    brief: [
      title + " (" + total + ")",
      ...rows.filter((r) => r.count).map((r) => r.label + " " + r.count),
    ].join(" · "),
  };
}

export function ratingTone(value: Rating) {
  return value === "critical" || value === "high"
    ? "blocked"
    : value === "medium"
      ? "warning"
      : value === "low"
        ? "info"
        : "neutral";
}

export function ratingBadge(issue: CrossProjectIssue): VocabularyLabel {
  const value = reviewRating(issue.finding);
  const source = humanReviewed(issue.finding) ? "Analyst" : "AI";
  return {
    label: source + " · " + ratingLabel(value),
    tone: ratingTone(value),
  };
}
