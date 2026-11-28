import type { Query, QueryKey } from "@tanstack/react-query";

import type { PublicAPI } from "../../api/client";
import { queryKeys } from "../../api/query-keys";
import { getRun, isTerminalRunState, type RunStatus } from "../../api/runs";
import { pollInterval } from "../../app/polling";

/** How often a Run that waits for its model route is read again. */
const WAITING_POLL_MS = 20_000;
/** The earliest next read while automatic recovery is due. */
const RECOVERY_POLL_MIN_MS = 2_000;

const whileWaiting = pollInterval<RunStatus>({
  interval: WAITING_POLL_MS,
  settled: (run) => run.state !== "waiting",
});

/**
 * Model recovery (RUN-R30) changes a waiting Run without a Run event: its
 * next automatic check, or the end of automatic recovery, can pass while
 * nothing else happens. The Run is read when the earlier of the two is due,
 * at least 2 s ahead.
 */
function recoveryDelay(run: RunStatus): number {
  const recovery = run.recovery;
  if (recovery === undefined || recovery.requiresRetry) return WAITING_POLL_MS;
  const due = Math.min(
    Date.parse(recovery.nextRetryAt ?? recovery.automaticUntil),
    Date.parse(recovery.automaticUntil),
  );
  return Number.isFinite(due)
    ? Math.max(RECOVERY_POLL_MIN_MS, due - Date.now())
    : RECOVERY_POLL_MIN_MS;
}

const whileActive = pollInterval<RunStatus>({
  interval: 2_000,
  settled: (run) => isTerminalRunState(run.state),
});

/** Shared Run cache and failed-read backoff. Run/Inbox pages receive lifecycle
 * events and poll only during model recovery. Finding views without that stream
 * opt into active polling, which stops on terminal state or permanent refusal. */
export function runStatusQuery(
  api: PublicAPI,
  runId: string,
  pollUntilTerminal = false,
) {
  return {
    queryKey: queryKeys.runs.detail(runId),
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      getRun(api, runId, signal),
    refetchInterval: (query: Query<RunStatus, Error, RunStatus, QueryKey>) => {
      if (pollUntilTerminal) return whileActive(query);
      const next = whileWaiting(query);
      const run = query.state.data;
      return next === false ||
        query.state.status === "error" ||
        run === undefined
        ? next
        : Math.min(next, recoveryDelay(run));
    },
  };
}
