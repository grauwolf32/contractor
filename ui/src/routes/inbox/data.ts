/**
 * The Inbox reads: the cross-project lists (src/api/cross-project.ts) with
 * the Inbox check states, so they match the rail badge and share its reads;
 * the owner's Runs (failed, succeeded and active, first page each); the
 * workspace counters of listed checks; a window of report statuses for
 * checks that finished in the last 7 days; and queue admission.
 *
 * Per-check reads (workspace counters and reports) are pinned to the
 * check's revision like the cross-project reads: the polled check pages
 * decide when they change. Run lists and queue admission are polled on the
 * same 20 s interval. Failures never throw: they are counted for the page's
 * notice.
 */
import {
  useQueries,
  useQuery,
  useQueryClient,
  type Query,
  type QueryKey,
  type UseQueryResult,
} from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useState } from "react";

import { getAuditWorkspace, type AuditWorkspace } from "../../api/audits";
import { usePublicAPI } from "../../api/context";
import {
  CROSS_PROJECT_LIMITS,
  REPORT_WINDOW_SIZE,
  cachedRevisions,
  useAllChecks,
  useAllPossibleIssues,
  useInboxSummary,
  useProjectsIndex,
  type AllChecks,
  type AllPossibleIssues,
  type CrossProjectCheck,
  type InboxSummary,
} from "../../api/cross-project";
import {
  loadReportAvailability,
  reportAvailabilityKey,
} from "../../api/report-availability";

import { queryKeys } from "../../api/query-keys";
import {
  listRunQueue,
  getOwnerQueueControl,
  type OwnerQueueControl,
} from "../../api/queue";
import {
  listRuns,
  type RunPage,
  type RunStatus,
  type RunSummary,
} from "../../api/runs";
import { getWorkflow, type WorkflowResource } from "../../api/workflows";
import { pollInterval } from "../../app/polling";
import {
  parseWorkflowIdentity,
  requireWorkflowOutputs,
  type WorkflowIdentity,
  type WorkflowOutputSlot,
} from "../runs/output-model";
import { runStatusQuery } from "../runs/status";
import {
  buildInbox,
  COUNTED_CHECK_STATES,
  finishedRecently,
  LISTED_CHECK_STATES,
  recentRuns,
  waitingRuns,
  type InboxModel,
  type InboxSectionId,
  type Shown,
} from "./model";

const POLL_MS = CROSS_PROJECT_LIMITS.pollMs;

// Run lists and queue admission: polled while the page is visible, backing
// off while reads fail.
const POLLED = {
  staleTime: POLL_MS,
  refetchInterval: pollInterval({ interval: POLL_MS }),
} as const;

/**
 * A read pinned to a check revision: once it has data it is never
 * refetched; a failed read retries on the poll interval, backing off. The
 * list and the check detail read a check's workspace with these options.
 */
export function pinned<T>() {
  return {
    staleTime: (query: Query<T, Error, T, QueryKey>) =>
      query.state.data === undefined ? 0 : ("static" as const),
    refetchInterval: pollInterval<T>({
      interval: POLL_MS,
      settled: () => true,
    }),
  };
}

function uniqueBy<T>(items: readonly T[], key: (item: T) => string): T[] {
  const seen = new Set<string>();
  return items.filter((item) => {
    const value = key(item);
    if (seen.has(value)) return false;
    seen.add(value);
    return true;
  });
}

/** The current time, advanced every minute, for the 7-day windows. */
function useNow(intervalMs = 60_000): number {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), intervalMs);
    return () => window.clearInterval(timer);
  }, [intervalMs]);
  return now;
}

interface PerCheck<T> {
  /** Settled data (or the previous revision's) by check ID. */
  byCheck: Map<string, T>;
  failed: number;
  pending: boolean;
}

function usePerCheckReads<T>(
  checks: readonly CrossProjectCheck[],
  scope: QueryKey,
  keyOf: (auditId: string, revision: number) => QueryKey,
  load: (auditId: string, signal: AbortSignal) => Promise<T>,
): PerCheck<T> {
  const queryClient = useQueryClient();
  const queries = useMemo(() => {
    if (!checks.length) return [];
    const previous = cachedRevisions(queryClient, scope);
    return checks.map((check) => {
      const { auditId, revision } = check.audit;
      const key = keyOf(auditId, revision);
      const placeholder = previous<T>(key.slice(0, -1));
      return {
        queryKey: key,
        queryFn: ({ signal }: { signal: AbortSignal }) => load(auditId, signal),
        ...pinned<T>(),
        ...(placeholder === undefined ? {} : { placeholderData: placeholder }),
      };
    });
  }, [checks, scope, keyOf, load, queryClient]);
  const combine = useCallback(
    (results: UseQueryResult<T>[]): PerCheck<T> => {
      const byCheck = new Map<string, T>();
      let failed = 0;
      let pending = false;
      results.forEach((result, position) => {
        const check = checks[position];
        if (check === undefined) return;
        if (result.data !== undefined)
          byCheck.set(check.audit.auditId, result.data);
        if (result.isError) failed += 1;
        if (result.isPending) pending = true;
      });
      return { byCheck, failed, pending };
    },
    [checks],
  );
  return useQueries({ queries, combine });
}

/** Declared outputs of a Workflow version; null when they cannot be read. */
type WorkflowOutputs = Record<string, WorkflowOutputSlot> | null;

function workflowKey(identity: WorkflowIdentity): string {
  return `${identity.name}@${identity.version}`;
}

interface RunStatuses {
  byRun: Map<string, RunStatus>;
  /** Runs whose status could not be read. */
  failed: Set<string>;
  pending: boolean;
}

export interface RunList {
  query: UseQueryResult<RunPage>;
  recent: Shown<RunSummary>;
}

export interface InboxData {
  now: number;
  model: InboxModel;
  summary: InboxSummary;
  issues: AllPossibleIssues;
  checks: AllChecks;
  /** A read window ended before the complete list. */
  limited: Record<InboxSectionId, boolean>;
  moreReportCandidates: boolean;
  failedRuns: RunList;
  succeededRuns: RunList;
  activeRuns: UseQueryResult<RunPage>;
  /** Project names by ID, for Runs that belong to a project. */
  projectNames: Map<string, string>;
  runStatuses: RunStatuses;
  /** Declared outputs by "name@version"; absent while loading. */
  workflowOutputs: Map<string, WorkflowOutputs>;
  workspaces: PerCheck<AuditWorkspace>;
  /** Owner queue admission. */
  queue: UseQueryResult<OwnerQueueControl>;
  /** A section's reads have not settled yet. */
  pending: Record<InboxSectionId, boolean>;
  /** A read behind a section failed, so an empty section may not be empty. */
  unavailable: Record<InboxSectionId, boolean>;
  /** Some read failed; the lists may be incomplete. */
  incomplete: boolean;
  /** Retries every failed read and refreshes the polled ones. */
  retry: () => Promise<void>;
}

const NO_RUNS: RunSummary[] = [];

export function useInboxData(): InboxData {
  const api = usePublicAPI();
  const queryClient = useQueryClient();
  const now = useNow();

  // The same reads as the rail badge (useInboxSummary).
  const summary = useInboxSummary();
  const issues = useAllPossibleIssues({
    needsReview: true,
  });
  // Several states: the per-project check pages every list above shares.
  const checks = useAllChecks({ states: LISTED_CHECK_STATES });
  const index = useProjectsIndex();
  const projectNames = useMemo(
    () =>
      new Map(
        index.projects.map((project) => [project.projectId, project.name]),
      ),
    [index.projects],
  );

  const counted = useMemo(
    () =>
      checks.checks.filter((check) =>
        COUNTED_CHECK_STATES.has(check.audit.state),
      ),
    [checks.checks],
  );
  const loadWorkspace = useCallback(
    (auditId: string, signal: AbortSignal) =>
      getAuditWorkspace(api, auditId, signal),
    [api],
  );
  const workspaces = usePerCheckReads(
    counted,
    queryKeys.inbox.all,
    queryKeys.inbox.workspace,
    loadWorkspace,
  );

  // Ready lists available reports of checks that finished in the last 7 days.
  // A completed check can retain its results with tasks and have no report;
  // its unavailable projection is an ordinary successful read.
  const finished = useMemo(
    () => checks.checks.filter((check) => finishedRecently(check, now)),
    [checks.checks, now],
  );
  const reportWindow = useMemo(
    () => finished.slice(0, REPORT_WINDOW_SIZE),
    [finished],
  );
  const moreReportCandidates = finished.length > reportWindow.length;
  const loadReport = useCallback(
    (auditId: string, signal: AbortSignal) =>
      loadReportAvailability(api, auditId, signal),
    [api],
  );
  const reportReads = usePerCheckReads(
    reportWindow,
    queryKeys.crossProject.all,
    reportAvailabilityKey,
    loadReport,
  );
  const failed = useQuery({
    queryKey: queryKeys.runs.list({ state: "failed" }),
    queryFn: () => listRuns(api, { state: "failed" }),
    ...POLLED,
  });
  const succeeded = useQuery({
    queryKey: queryKeys.runs.list({ state: "succeeded" }),
    queryFn: () => listRuns(api, { state: "succeeded" }),
    ...POLLED,
  });
  const active = useQuery({
    queryKey: queryKeys.runs.list({ lifecycle: "active" }),
    queryFn: () => listRuns(api, { lifecycle: "active" }),
    ...POLLED,
  });
  // At most 32 pending questions per owner. The unfiltered active page
  // can be full of unrelated Runs.
  const questions = useQuery({
    queryKey: queryKeys.queue.list(undefined, undefined, undefined, true),
    queryFn: ({ signal }) => listRunQueue(api, { awaitingInput: true }, signal),
    ...POLLED,
  });
  const queue = useQuery({
    queryKey: queryKeys.queue.control,
    queryFn: () => getOwnerQueueControl(api),
    ...POLLED,
  });

  const failedRecent = useMemo(
    () => recentRuns(failed.data?.items ?? NO_RUNS, now),
    [failed.data, now],
  );
  const succeededRecent = useMemo(
    () => recentRuns(succeeded.data?.items ?? NO_RUNS, now),
    [succeeded.data, now],
  );
  const waiting = useMemo(
    () => waitingRuns(active.data?.items ?? NO_RUNS),
    [active.data],
  );

  // Status of each listed Run: the cause of a failure, whether a waiting Run
  // is retrying periodically, and the outputs of a finished one.
  const statusRuns = useMemo(
    () =>
      uniqueBy(
        [...waiting, ...failedRecent.shown, ...succeededRecent.shown],
        (run) => run.runId,
      ),
    [failedRecent.shown, succeededRecent.shown, waiting],
  );
  const statusQueries = useMemo(
    () =>
      statusRuns.map((run) => ({
        ...runStatusQuery(api, run.runId),
        // A terminal Run's status no longer changes the Inbox's view of it.
        staleTime: run.state === "waiting" ? POLL_MS : 60_000,
      })),
    [api, statusRuns],
  );
  const combineStatuses = useCallback(
    (results: UseQueryResult<RunStatus>[]): RunStatuses => {
      const byRun = new Map<string, RunStatus>();
      const failedRuns = new Set<string>();
      let pending = false;
      results.forEach((result, position) => {
        const run = statusRuns[position];
        if (run === undefined) return;
        if (result.data !== undefined) byRun.set(run.runId, result.data);
        if (result.isError) failedRuns.add(run.runId);
        if (result.isPending) pending = true;
      });
      return { byRun, failed: failedRuns, pending };
    },
    [statusRuns],
  );
  const runStatuses = useQueries({
    queries: statusQueries,
    combine: combineStatuses,
  });

  // The declared outputs of finished Runs' Workflow versions, to find the
  // primary result (UUS:102-103: never an arbitrary file instead).
  const identities = useMemo(
    () =>
      uniqueBy(
        succeededRecent.shown.flatMap((run) => {
          const identity = parseWorkflowIdentity(run.workflow);
          return identity === undefined ? [] : [identity];
        }),
        workflowKey,
      ),
    [succeededRecent.shown],
  );
  const contractQueries = useMemo(
    () =>
      identities.map((identity) => ({
        queryKey: queryKeys.workflows.detail(identity.name, identity.version),
        queryFn: ({ signal }: { signal: AbortSignal }) =>
          getWorkflow(api, identity.name, identity.version, signal),
        staleTime: Number.POSITIVE_INFINITY,
      })),
    [api, identities],
  );
  const combineContracts = useCallback(
    (results: UseQueryResult<WorkflowResource>[]) => {
      const outputs = new Map<string, WorkflowOutputs>();
      results.forEach((result, position) => {
        const identity = identities[position];
        if (identity === undefined) return;
        if (result.data !== undefined) {
          try {
            outputs.set(
              workflowKey(identity),
              requireWorkflowOutputs(result.data, identity),
            );
          } catch {
            outputs.set(workflowKey(identity), null);
          }
        } else if (result.isError) outputs.set(workflowKey(identity), null);
      });
      return outputs;
    },
    [identities],
  );
  const workflowOutputs = useQueries({
    queries: contractQueries,
    combine: combineContracts,
  });

  const model = useMemo(
    () =>
      buildInbox({
        now,
        issues: issues.issues,
        questions: questions.data?.items,
        checks: checks.checks,
        availability: reportReads.byCheck,
        workspaces: workspaces.byCheck,
        failedRuns: failedRecent,
        succeededRuns: succeededRecent,
        waitingRuns: waiting,
        runStatuses: runStatuses.byRun,
      }),
    [
      checks.checks,
      failedRecent,
      issues.issues,
      questions.data,
      now,
      reportReads.byCheck,
      runStatuses.byRun,
      succeededRecent,
      waiting,
      workspaces.byCheck,
    ],
  );

  const indexFailed = checks.error !== null;
  const pending: Record<InboxSectionId, boolean> = {
    decide: issues.isPending || questions.isPending,
    unblock:
      checks.isPending ||
      failed.isPending ||
      active.isPending ||
      workspaces.pending ||
      (waiting.length > 0 && runStatuses.pending),
    ready: checks.isPending || reportReads.pending || succeeded.isPending,
    running: checks.isPending || active.isPending,
  };
  const unavailable: Record<InboxSectionId, boolean> = {
    decide: questions.isError || issues.partial || issues.error !== null,
    unblock:
      checks.partial ||
      indexFailed ||
      failed.isError ||
      active.isError ||
      waiting.some((run) => runStatuses.failed.has(run.runId)) ||
      workspaces.failed > 0,
    ready:
      checks.partial ||
      indexFailed ||
      reportReads.failed > 0 ||
      succeeded.isError,
    running: checks.partial || indexFailed || active.isError,
  };
  // Runs sort by creation time. No finish time on page one can rule out a
  // recent completion later in the list.
  const limited = {
    decide: issues.truncated || !!questions.data?.page.hasMore,
    unblock:
      checks.truncated ||
      !!active.data?.page.hasMore ||
      !!failed.data?.page.hasMore,
    ready:
      checks.truncated ||
      moreReportCandidates ||
      !!succeeded.data?.page.hasMore,
    running: checks.truncated,
  };
  const incomplete =
    summary.partial ||
    Object.values(unavailable).some(Boolean) ||
    runStatuses.failed.size > 0 ||
    queue.isError;

  const refetchChecks = checks.refetch;
  const retry = useCallback(async () => {
    await Promise.all([
      // The project index, check pages and every failed per-check read.
      refetchChecks(),
      queryClient.refetchQueries({
        queryKey: queryKeys.inbox.all,
        type: "active",
        predicate: (query) => query.state.status === "error",
      }),
      queryClient.refetchQueries({
        queryKey: queryKeys.runs.all,
        type: "active",
        predicate: (query) =>
          query.state.status === "error" || query.queryKey[1] === "list",
      }),
      queryClient.refetchQueries({
        queryKey: queryKeys.queue.all,
        type: "active",
      }),
    ]);
  }, [queryClient, refetchChecks]);

  return {
    now,
    model,
    summary,
    issues,
    checks,
    moreReportCandidates,
    limited,
    failedRuns: { query: failed, recent: failedRecent },
    succeededRuns: { query: succeeded, recent: succeededRecent },
    activeRuns: active,
    projectNames,
    runStatuses,
    workflowOutputs,
    workspaces,
    queue,
    pending,
    unavailable,
    incomplete,
    retry,
  };
}
