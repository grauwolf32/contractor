import { TERMINAL_RUN_STATES, type RunSummary } from "../../api/runs";
import { formatElapsed, formatNumber, plural } from "../../app/format";
import { RUN_STATE_LABELS } from "../../app/vocabulary";
import { Icon } from "../../app/icon";
import { parseWorkflowIdentity } from "./output-model";
import { elapsedOnPage } from "./run-state";

/** The list endpoint pages after filtering. Its sample is never a period total. */
export function CompletedPageSummary({
  items: rows,
}: {
  items: readonly RunSummary[] | undefined;
}) {
  const items = rows ?? [];
  const counts = TERMINAL_RUN_STATES.map((state) => ({
    state,
    count: items.filter((run) => run.state === state).length,
  }));
  const workflows = new Set(
    items.map(
      (run) => parseWorkflowIdentity(run.workflow)?.name ?? run.workflow,
    ),
  );
  const times = items
    .map(elapsedOnPage)
    .filter((t) => t !== undefined)
    .sort((a, b) => a - b);
  const mid = Math.floor(times.length / 2);
  const median = times.length
    ? (times[mid]! + times[Math.floor((times.length - 1) / 2)]!) / 2
    : undefined;
  return (
    <section
      className="runs-snapshot"
      aria-label="Completed Runs on this page"
      aria-busy={!rows}
    >
      <div className="runs-distribution">
        <div className="runs-snapshot-title">
          <strong>{rows ? plural(items.length, "run") : "— runs"}</strong> on
          this page
        </div>
        <div className="runs-distribution-track" aria-hidden="true">
          {counts.map(
            ({ state, count }) =>
              count > 0 && (
                <span key={state} data-state={state} style={{ flex: count }} />
              ),
          )}
        </div>
        <div className="runs-distribution-key">
          {counts.map(({ state, count }) => (
            <span key={state}>
              <i data-state={state} />
              {RUN_STATE_LABELS[state].label}{" "}
              <b>{rows ? formatNumber(count) : "—"}</b>
            </span>
          ))}
        </div>
      </div>
      <div className="runs-snapshot-stat">
        <span>
          <Icon name="workflow" size={15} /> Workflows
        </span>
        <strong>{rows ? formatNumber(workflows.size) : "—"}</strong>
      </div>
      <div
        className="runs-snapshot-stat"
        title="From creation to finish, including queue time"
      >
        <span>
          <Icon name="history" size={15} /> Median elapsed
        </span>
        <strong>{formatElapsed(median)}</strong>
        {times.length !== items.length && (
          <small>
            {times.length} of {items.length} timed
          </small>
        )}
      </div>
    </section>
  );
}
