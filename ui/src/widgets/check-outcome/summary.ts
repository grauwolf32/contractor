import type { Audit, AuditReport, AuditWorkspace } from "../../api/audits";
import type { LLMCost } from "../../api/llm-cost";
import { formatNumber, formatUSD, plural } from "../../app/format";
import { checkStateLabel, reportStatusLabel } from "../../app/vocabulary";
import { auditProfileLabel } from "../../modules/checks/labels";
import { costBasis } from "../llm-cost/basis";

export function checkSpend(cost: LLMCost | undefined, loading: boolean) {
  if (!cost) return loading ? "Loading…" : "Unavailable";
  if (cost.amount === null || cost.coverage === "unavailable") {
    return cost.pending || cost.coverage === "pending"
      ? "Awaiting cost"
      : "Unavailable";
  }
  return [
    formatUSD(cost.amount),
    costBasis[cost.basis],
    cost.coverage === "partial" || cost.historicalGap ? "Partial" : "",
    cost.pending || cost.coverage === "pending" ? "Updating" : "",
  ]
    .filter(Boolean)
    .join(" · ");
}

export function reviewSummary(snapshot: AuditWorkspace) {
  const {
    needsReviewFindings: waiting,
    gaps,
    pendingTasks,
    totalTasks,
    completedTasks,
    executionState: state,
  } = snapshot;
  const work =
    totalTasks === 0
      ? "No accepted tasks"
      : `${formatNumber(completedTasks)} of ${plural(totalTasks, "task")}`;
  const review = snapshot.findings
    ? `${formatNumber(waiting)} of ${formatNumber(snapshot.findings)} awaiting review`
    : "No findings recorded";
  const limits = [
    gaps ? plural(gaps, "technical gap") : "",
    pendingTasks ? `${formatNumber(pendingTasks)} pending` : "",
  ]
    .filter(Boolean)
    .join(" · ");
  const next: "review" | "gaps" | "work" = waiting
    ? "review"
    : gaps
      ? "gaps"
      : "work";
  let headline: string;
  if (waiting)
    headline = `${plural(waiting, "issue")} ${waiting === 1 ? "needs" : "need"} a decision`;
  else if (gaps) headline = `${plural(gaps, "task")} without a result`;
  else if (state !== "completed")
    headline = `Check ${checkStateLabel(state).label.toLowerCase()}`;
  else if (!totalTasks) headline = "No tasks were accepted";
  else if (pendingTasks)
    headline = `${plural(pendingTasks, "task")} still pending`;
  else headline = "No decisions pending";

  const note = gaps
    ? `${plural(gaps, "task")} ${gaps === 1 ? "has" : "have"} a technical gap. Coverage is incomplete.`
    : waiting
      ? "Review the evidence to decide which issues to confirm."
      : state === "failed" || state === "cancelled"
        ? "Only work recorded before the check stopped is included."
        : state !== "completed" || pendingTasks
          ? "These counts can change as work is collected."
          : !totalTasks
            ? "There is no recorded task coverage for this check."
            : "This summary covers only the work recorded for this check.";
  return { work, review, limits, next, headline, note };
}

export function teamBrief(
  audit: Audit,
  project: string | undefined,
  snapshot: AuditWorkspace,
  spend: string,
  report: AuditReport["status"] | undefined,
) {
  const { work, review, limits, headline, note } = reviewSummary(snapshot);
  return [
    [project, auditProfileLabel(audit)].filter(Boolean).join(" · "),
    `As of ${new Date(snapshot.asOf).toUTCString()} · Check ${checkStateLabel(audit.state).label.toLowerCase()}`,
    `${headline}. ${note}`,
    `Work completed — ${work}${limits ? " · " + limits : ""}`,
    `Analyst review — ${review}`,
    "Check LLM cost — " + spend,
    report && "Report — " + reportStatusLabel(report).label,
  ]
    .filter(Boolean)
    .join("\n");
}
