import { useId, useRef, useState, type ReactNode } from "react";
import type { Audit, AuditReport, AuditWorkspace } from "../../api/audits";
import type { LLMCost } from "../../api/llm-cost";
import { Icon } from "../../app/icon";
import { checkStateLabel } from "../../app/vocabulary";
import { Button, ButtonLink, StatusChip } from "../../ui";
import { checkSpend, reviewSummary, teamBrief } from "./summary";
import "./outcome.css";

interface Props {
  audit: Audit;
  project: string | undefined;
  snapshot: AuditWorkspace | undefined;
  spend: LLMCost | undefined;
  loading: boolean;
  loadingCost: boolean;
  retry: () => void;
  context: "project" | "check" | "report";
  report?: AuditReport["status"] | undefined;
  selection?: ReactNode;
  links: {
    review: string;
    gaps: string;
    work: string;
    check?: string;
    report?: string;
  };
}

export function Brief({ text, id }: { text: string; id: string }) {
  const ref = useRef<HTMLParagraphElement>(null);
  const [feedback, setFeedback] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setFeedback("Brief copied");
    } catch {
      if (ref.current) window.getSelection()?.selectAllChildren(ref.current);
      setFeedback("Copy the brief manually.");
    }
  }
  return (
    <div id={id} className="outcome-brief">
      <p ref={ref}>{text}</p>
      <div className="outcome-actions">
        <Button size="sm" onClick={() => void copy()}>
          <Icon name="copy" size={14} />
          Copy brief
        </Button>
        <span className="ui-caption" role="status">
          {feedback}
        </span>
      </div>
    </div>
  );
}

export function CheckOutcome({
  audit,
  project,
  snapshot,
  spend,
  loading,
  loadingCost,
  retry,
  context,
  selection,
  report,
  links,
}: Props) {
  const [expandedCheck, setExpandedCheck] = useState<string>();
  const open = expandedCheck === audit.auditId;
  const briefId = useId();
  if (audit.state === "draft" || audit.state === "deleting") return null;
  const state = checkStateLabel(audit.state);
  const summary = snapshot && reviewSummary(snapshot);
  const cost = checkSpend(spend, loadingCost);
  const brief =
    snapshot && open
      ? teamBrief(audit, project, snapshot, cost, report)
      : undefined;
  const next = summary?.next;
  const compact = context === "check";
  const action =
    next === "review"
      ? "Review issues"
      : next === "gaps"
        ? "View gaps"
        : "View work";
  return (
    <section
      className="check-outcome"
      aria-label="Check outcome"
      data-context={context}
    >
      {compact ? null : (
        <div className="outcome-head">
          <div className="outcome-caption">
            {context === "report" ? "Current check status" : "Check outcome"}
            <StatusChip tone={state.tone} size="sm">
              {state.label}
            </StatusChip>
            {next === "review" || next === "gaps" ? (
              <StatusChip tone="review" size="sm">
                {next === "review" ? "Review pending" : "Coverage gaps"}
              </StatusChip>
            ) : null}
          </div>
          {selection}
        </div>
      )}
      {!snapshot || !summary ? (
        <div className="outcome-actions">
          <span className="ui-caption">
            {loading
              ? "Updating check summary…"
              : "Current check summary unavailable."}
          </span>
          {!loading ? (
            <Button size="sm" onClick={retry}>
              Retry summary
            </Button>
          ) : null}
          {links.check ? (
            <ButtonLink size="sm" to={links.check}>
              Open check
            </ButtonLink>
          ) : null}
        </div>
      ) : (
        <>
          <div className="outcome-message">
            <h2>{summary.headline}</h2>
            <p>{summary.note}</p>
          </div>
          {!compact ? (
            <dl className="outcome-metrics">
              <div>
                <dt>Work completed</dt>
                <dd>{summary.work}</dd>
                {summary.limits ? (
                  <dd className="outcome-limits">{summary.limits}</dd>
                ) : null}
              </div>
              <div>
                <dt>Analyst review</dt>
                <dd
                  data-pending={snapshot.needsReviewFindings > 0 || undefined}
                >
                  {summary.review}
                </dd>
              </div>
              <div>
                <dt>Check LLM cost</dt>
                <dd>{cost}</dd>
              </div>
            </dl>
          ) : null}
          <div className="outcome-actions">
            {next && (next !== "work" || !links.check) ? (
              <ButtonLink size="sm" variant="primary" to={links[next]}>
                {action}
                <Icon name="arrow-right" size={14} />
              </ButtonLink>
            ) : null}
            {next === "review" && snapshot.gaps > 0 ? (
              <ButtonLink size="sm" to={links.gaps}>
                View gaps
              </ButtonLink>
            ) : null}
            {links.check ? (
              <ButtonLink
                size="sm"
                variant={next === "work" ? "primary" : "secondary"}
                to={links.check}
              >
                Open check
              </ButtonLink>
            ) : null}
            <Button
              size="sm"
              aria-expanded={open}
              aria-controls={open ? briefId : undefined}
              onClick={() => setExpandedCheck(open ? undefined : audit.auditId)}
            >
              <Icon name="reports" size={14} />
              Team brief
            </Button>
            {links.report ? (
              <ButtonLink variant="ghost" size="sm" to={links.report}>
                View report
              </ButtonLink>
            ) : null}
          </div>
          {brief ? <Brief key={brief} id={briefId} text={brief} /> : null}
        </>
      )}
    </section>
  );
}
