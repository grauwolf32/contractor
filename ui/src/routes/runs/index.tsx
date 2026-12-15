import "./runs.css";
import { useId } from "react";
import { Link, useSearchParams } from "react-router";

import { TERMINAL_RUN_STATES } from "../../api/runs";
import { useDocumentTitle } from "../../app/document-title";
import { QueuePanel } from "../queue";
import { useQueueAdmission } from "./admission";
import { RunPerformancePanel } from "./performance";
import { RunSpendPanel } from "./spend";
import { RunFailuresPanel } from "./failures";
import { CompletedRunsPanel } from "./list";

/**
 * The one Runs destination (S18): Queue by default, Completed at
 * ?view=completed. A terminal ?state=… without a view opens Completed.
 */
export function RunsRoute() {
  const [searchParams] = useSearchParams();
  const titleId = useId();
  const requestedView = searchParams.get("view");
  const scope = searchParams.get("scope");
  function runsViewLink(view: string) {
    const next = new URLSearchParams({ view });
    if (scope === "eval" || scope === "all") next.set("scope", scope);
    if (view !== "completed" && (performance || spend || failures)) {
      const projectId = searchParams.get("projectId");
      if (projectId) next.set("projectId", projectId);
      if (searchParams.get("days") === "30") next.set("days", "30");
    }
    return "/runs?" + next.toString();
  }
  const requestedState = searchParams.get("state");
  const terminalStateDeepLink = TERMINAL_RUN_STATES.some(
    (state) => state === requestedState,
  );
  const performance = requestedView === "performance";
  const spend = requestedView === "spend";
  const failures = requestedView === "failures";
  const completed =
    requestedView === "completed" ||
    (requestedView === null && terminalStateDeepLink);
  useDocumentTitle(
    performance
      ? "Performance · Runs"
      : spend
        ? "Spend · Runs"
        : failures
          ? "Failures · Runs"
          : completed
            ? "Completed · Runs"
            : "Queue · Runs",
  );
  const admission = useQueueAdmission();

  return (
    <div className="runs-page">
      <section className="runs-surface" aria-labelledby={titleId}>
        <header className="runs-head">
          <div className="runs-head-text">
            <h1 id={titleId} className="runs-title">
              Runs
            </h1>
            <p className="runs-subtitle">
              Track execution, investigate failures and understand LLM spend.
            </p>
          </div>
          {admission.control}
        </header>
        {admission.notice === null ? null : (
          <div className="runs-head-notice">{admission.notice}</div>
        )}
        <nav className="runs-views" aria-label="Run views">
          <Link
            to="/runs"
            className="runs-view-link"
            aria-current={
              completed || failures || spend || performance ? undefined : "page"
            }
          >
            Queue
          </Link>
          <Link
            to={runsViewLink("completed")}
            className="runs-view-link"
            aria-current={completed ? "page" : undefined}
          >
            Completed
          </Link>
          <Link
            to={runsViewLink("failures")}
            className="runs-view-link"
            aria-current={failures ? "page" : undefined}
          >
            Failures
          </Link>
          <Link
            to={runsViewLink("spend")}
            className="runs-view-link"
            aria-current={spend ? "page" : undefined}
          >
            Spend
          </Link>
          <Link
            to={runsViewLink("performance")}
            className="runs-view-link"
            aria-current={performance ? "page" : undefined}
          >
            Performance
          </Link>
        </nav>
        {performance ? (
          <RunPerformancePanel />
        ) : spend ? (
          <RunSpendPanel />
        ) : failures ? (
          <RunFailuresPanel />
        ) : completed ? (
          <CompletedRunsPanel />
        ) : (
          <QueuePanel />
        )}
      </section>
    </div>
  );
}
