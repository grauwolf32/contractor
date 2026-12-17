/**
 * What the Inbox lists and in which order (.local/docs/design/ui/v3b-build-contract.md
 * §5, UUS:26-27): decisions first, then blocked work, finished results and
 * running checks. Everything here is pure, so the sections can be tested
 * without a Server.
 */
import { RESOURCE_ID } from "../../api/contract";
import type { AuditState, AuditWorkspace } from "../../api/audits";
import type {
  CrossProjectCheck,
  CrossProjectIssue,
  CrossProjectReport,
} from "../../api/cross-project";
import type { QueueItem } from "../../api/queue";
import type { RunStatus, RunSummary } from "../../api/runs";
import {
  INBOX_AUDIT_STATES,
  INBOX_LISTED_AUDIT_STATES,
  OPEN_AUDIT_STATES,
  WORKING_AUDIT_STATES,
} from "../../api/states";
import { plural } from "../../app/format";

/** How far back failed and finished work counts as new: 7 days. */
const RECENT_MS = 7 * 24 * 60 * 60 * 1000;
/** Rows per kind in Unblock and Ready before "See all …". */
const SHOWN_PER_KIND = 5;

export type InboxSectionId = "decide" | "unblock" | "ready" | "running";

/** The selected item, as `?item=` holds it. */
export type InboxRef =
  | { kind: "issue"; projectId: string; findingId: string }
  | { kind: "run"; runId: string }
  | { kind: "check"; auditId: string }
  | { kind: "report"; auditId: string };

/** Why a check is listed. */
type CheckReason = "paused" | "failed" | "gaps" | "running" | "finished";

/** Why a Run is listed. */
type RunReason = "answer" | "model" | "failed" | "finished";

interface RowBase {
  /**
   * `refKey(ref)`. A running check that is also stuck shows in Unblock and
   * in Running under one key; `section` tells the two rows apart.
   */
  key: string;
  ref: InboxRef;
  section: InboxSectionId;
}

export type InboxRow =
  | (RowBase & { type: "issue"; issue: CrossProjectIssue })
  | (RowBase & {
      type: "check";
      check: CrossProjectCheck;
      reason: CheckReason;
      workspace: AuditWorkspace | undefined;
    })
  | (RowBase & { type: "report"; report: CrossProjectReport })
  | (RowBase & {
      type: "run";
      run: RunSummary;
      reason: RunReason;
      expiresAt?: string;
      projectName?: string;
      status: RunStatus | undefined;
    });

export type InboxRowOf<T extends InboxRow["type"]> = Extract<
  InboxRow,
  { type: T }
>;

/** A list cut to SHOWN_PER_KIND rows; `hidden` more matched. */
export interface Shown<T> {
  shown: T[];
  hidden: number;
}

interface InboxInput {
  /** Milliseconds since the epoch; the 7-day window ends here. */
  now: number;
  /** Possible issues that need a review, newest first. */
  issues: readonly CrossProjectIssue[];
  /** Listed checks, newest first. */
  checks: readonly CrossProjectCheck[];
  /** Only checks with a settled availability result can be classified. */
  availability: ReadonlyMap<string, CrossProjectReport["report"] | null>;
  /** Workspace counters by check ID. */
  workspaces: ReadonlyMap<string, AuditWorkspace>;
  /** Failed Runs of the last 7 days (see `recentRuns`). */
  failedRuns: Shown<RunSummary>;
  /** Succeeded Runs of the last 7 days. */
  succeededRuns: Shown<RunSummary>;
  /** Runs waiting for the model on the first active page. */
  questions?: readonly QueueItem[] | undefined;
  waitingRuns: readonly RunSummary[];
  /** Run status by Run ID, where it has been read. */
  runStatuses: ReadonlyMap<string, RunStatus>;
}

export interface InboxModel {
  decide: InboxRow[];
  unblock: InboxRow[];
  ready: InboxRow[];
  running: InboxRow[];
  /**
   * Every row in display order, what J, K and the arrow keys move through. A
   * check listed in two sections is two rows here, so the keys follow the
   * rows as shown.
   */
  order: InboxRow[];
  /** Known matches beyond the visible rows in Unblock and Ready. */
  hiddenWaiting: number;
  hiddenReports: number;
  hiddenFinishedChecks: number;
}

/** Checks the Inbox lists in one of its sections. */
export const LISTED_CHECK_STATES: readonly AuditState[] =
  INBOX_LISTED_AUDIT_STATES;

/** Checks whose stopped items show in Unblock (the Inbox check states). */
const GAP_CHECK_STATES: ReadonlySet<AuditState> = new Set(INBOX_AUDIT_STATES);

/** Checks in Running: working or writing their report. */
const RUNNING_CHECK_STATES: ReadonlySet<AuditState> = new Set(
  WORKING_AUDIT_STATES,
);

/** Checks whose workspace counters the list shows. */
export const COUNTED_CHECK_STATES: ReadonlySet<AuditState> = new Set(
  OPEN_AUDIT_STATES,
);

function idsOf(ref: InboxRef): string[] {
  switch (ref.kind) {
    case "issue":
      return [ref.projectId, ref.findingId];
    case "run":
      return [ref.runId];
    case "check":
    case "report":
      return [ref.auditId];
  }
}

/**
 * "issue:<auditId>:<findingId>", "review:<auditId>:<requestId>",
 * "run:<runId>", "check:<auditId>" or "report:<auditId>". IDs may contain
 * ":", so each one is percent-encoded.
 */
export function refKey(ref: InboxRef): string {
  return [ref.kind, ...idsOf(ref).map(encodeURIComponent)].join(":");
}

/** The item a `?item=` value names; undefined for anything malformed. */
export function parseRefKey(
  value: string | null | undefined,
): InboxRef | undefined {
  if (value === null || value === undefined || value === "") return undefined;
  const [kind, ...parts] = value.split(":");
  let ids: string[];
  try {
    ids = parts.map((part) => decodeURIComponent(part));
  } catch {
    return undefined;
  }
  // Server IDs are ResourceIds; anything else in `?item=` is ignored.
  if (ids.some((id) => !RESOURCE_ID.test(id))) return undefined;
  const [first, second] = ids;
  if (first === undefined) return undefined;
  switch (kind) {
    case "issue":
      return ids.length === 2 && second !== undefined
        ? { kind, projectId: first, findingId: second }
        : undefined;
    case "run":
      return ids.length === 1 ? { kind, runId: first } : undefined;
    case "check":
    case "report":
      return ids.length === 1 ? { kind, auditId: first } : undefined;
    default:
      return undefined;
  }
}

/**
 * The Inbox URL's search for an item: "?item=issue:a:f". The key holds only
 * ID characters and percent escapes, so only "%" needs escaping here.
 */
export function inboxSearch(ref: InboxRef): string {
  return `?item=${refKey(ref).replaceAll("%", "%25")}`;
}

function time(value: string | undefined): number {
  if (value === undefined) return Number.NEGATIVE_INFINITY;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : Number.NEGATIVE_INFINITY;
}

/** When a Run ended, or last changed while it runs. */
export function runTime(run: Pick<RunSummary, "finishedAt" | "updatedAt">) {
  return run.finishedAt ?? run.updatedAt;
}

/** When a check ended, or last changed while it runs. */
function checkTime(check: CrossProjectCheck): string {
  return check.audit.finishedAt ?? check.audit.updatedAt;
}

/** Ended (or changed) in the last 7 days; a clock ahead of ours counts too. */
function isRecent(value: string | undefined, now: number): boolean {
  return time(value) >= now - RECENT_MS;
}

/** A check that finished in the last 7 days: Ready lists it or its report. */
export function finishedRecently(
  check: CrossProjectCheck,
  now: number,
): boolean {
  return check.audit.state === "completed" && isRecent(checkTime(check), now);
}

/**
 * Runs of one state that ended in the last 7 days, newest first, cut to
 * SHOWN_PER_KIND. The Server's first page is the newest Runs.
 */
export function recentRuns(
  runs: readonly RunSummary[],
  now: number,
): Shown<RunSummary> {
  const recent = runs
    .filter((run) => isRecent(runTime(run), now))
    .sort(
      (left, right) =>
        time(runTime(right)) - time(runTime(left)) ||
        (left.runId < right.runId ? -1 : left.runId > right.runId ? 1 : 0),
    );
  return {
    shown: recent.slice(0, SHOWN_PER_KIND),
    hidden: Math.max(0, recent.length - SHOWN_PER_KIND),
  };
}

/** Active Runs waiting for the model, newest first. Check recovery before cutting. */
export function waitingRuns(runs: readonly RunSummary[]): RunSummary[] {
  return runs
    .filter((run) => run.state === "waiting")
    .sort((left, right) => time(right.updatedAt) - time(left.updatedAt));
}

/** Show prolonged outages where an operator can request an earlier probe. */
function canSpeedUpRecovery(status: RunStatus | undefined): boolean {
  return status?.recovery?.phase === "periodic";
}

function cut<T>(items: readonly T[]): Shown<T> {
  return {
    shown: items.slice(0, SHOWN_PER_KIND),
    hidden: Math.max(0, items.length - SHOWN_PER_KIND),
  };
}

function checkRow(
  section: InboxSectionId,
  check: CrossProjectCheck,
  reason: CheckReason,
  workspaces: ReadonlyMap<string, AuditWorkspace>,
): InboxRow {
  const ref: InboxRef = { kind: "check", auditId: check.audit.auditId };
  return {
    key: refKey(ref),
    ref,
    section,
    type: "check",
    check,
    reason,
    workspace: workspaces.get(check.audit.auditId),
  };
}

function runRow(
  section: InboxSectionId,
  run: RunSummary,
  reason: RunReason,
  statuses: ReadonlyMap<string, RunStatus>,
): InboxRowOf<"run"> {
  const ref: InboxRef = { kind: "run", runId: run.runId };
  return {
    key: refKey(ref),
    ref,
    section,
    type: "run",
    run,
    reason,
    status: statuses.get(run.runId),
  };
}

/** The four sections and the keyboard order over them. */
export function buildInbox(input: InboxInput): InboxModel {
  const { now, workspaces, runStatuses } = input;

  const decide: InboxRow[] = [
    ...(input.questions ?? [])
      .flatMap((item): (InboxRowOf<"run"> & { expiresAt: string })[] => {
        if (!item.awaiting_input || !item.inputExpiresAt) return [];
        const { project, inputExpiresAt, ...run } = item;
        return [
          {
            ...runRow(
              "decide",
              {
                ...run,
                deletable: false,
                ...(project && { projectId: project.projectId }),
              },
              "answer",
              runStatuses,
            ),
            ...(project && { projectName: project.name }),
            expiresAt: inputExpiresAt,
          },
        ];
      })
      .sort((a, b) => Date.parse(a.expiresAt) - Date.parse(b.expiresAt)),
    ...input.issues.map((issue): InboxRow => {
      const ref: InboxRef = {
        kind: "issue",
        projectId: issue.finding.projectId,
        findingId: issue.finding.findingId,
      };
      return { key: refKey(ref), ref, section: "decide", type: "issue", issue };
    }),
  ];

  const checks = input.checks;
  const periodic = cut(
    input.waitingRuns.filter((run) =>
      canSpeedUpRecovery(runStatuses.get(run.runId)),
    ),
  );
  const unblock: InboxRow[] = [
    ...periodic.shown.map((run) =>
      runRow("unblock", run, "model", runStatuses),
    ),
    ...checks
      .filter((check) => check.audit.state === "paused")
      .map((check) => checkRow("unblock", check, "paused", workspaces)),
    ...checks
      .filter(
        (check) =>
          GAP_CHECK_STATES.has(check.audit.state) &&
          (workspaces.get(check.audit.auditId)?.gaps ?? 0) > 0,
      )
      .map((check) => checkRow("unblock", check, "gaps", workspaces)),
    ...checks
      .filter(
        (check) =>
          check.audit.state === "failed" && isRecent(checkTime(check), now),
      )
      .map((check) => checkRow("unblock", check, "failed", workspaces)),
    ...input.failedRuns.shown.map((run) =>
      runRow("unblock", run, "failed", runStatuses),
    ),
  ];

  const withReport: CrossProjectReport[] = [];
  const withoutReport: CrossProjectCheck[] = [];
  for (const check of checks) {
    const status = input.availability.get(check.audit.auditId);
    if (status === undefined || !finishedRecently(check, now)) continue;
    if (status?.status === "ready")
      withReport.push({ ...check, report: status });
    else withoutReport.push(check);
  }
  const reports = cut(withReport);
  const finished = cut(withoutReport);
  const ready: InboxRow[] = [
    ...reports.shown.map((report): InboxRow => {
      const ref: InboxRef = { kind: "report", auditId: report.audit.auditId };
      return {
        key: refKey(ref),
        ref,
        section: "ready",
        type: "report",
        report,
      };
    }),
    ...finished.shown.map((check) =>
      checkRow("ready", check, "finished", workspaces),
    ),
    ...input.succeededRuns.shown.map((run) =>
      runRow("ready", run, "finished", runStatuses),
    ),
  ];

  const running: InboxRow[] = checks
    .filter((check) => RUNNING_CHECK_STATES.has(check.audit.state))
    .map((check) => checkRow("running", check, "running", workspaces));

  return {
    decide,
    unblock,
    ready,
    running,
    order: [...decide, ...unblock, ...ready, ...running],
    hiddenWaiting: periodic.hidden,
    hiddenReports: reports.hidden,
    hiddenFinishedChecks: finished.hidden,
  };
}

/** Distinct items of rows; a check listed twice counts once. */
export function distinctCount(rows: readonly InboxRow[]): number {
  return new Set(rows.map((row) => row.key)).size;
}

interface SubtitleCounts {
  /** Items that need a decision; the rail badge's number. */
  decide: number;
  /** The decision total is a lower bound, or unknown if no row was read. */
  decideIncomplete?: boolean;
  limited?: boolean;
  unblock: number;
  ready: number;
  /** Running checks. */
  running: number;
}

/** "2 need you, 1 is stuck, 2 are ready, 1 check is running." */
export function inboxSubtitle(counts: SubtitleCounts): string {
  const parts = [
    counts.decide > 0
      ? `${counts.decideIncomplete ? "At least " : ""}${plural(counts.decide, "needs you", "need you")}`
      : counts.decideIncomplete
        ? "The decision count is incomplete"
        : "",
    counts.unblock > 0 ? plural(counts.unblock, "is stuck", "are stuck") : "",
    counts.ready > 0 ? plural(counts.ready, "is ready", "are ready") : "",
    counts.running > 0
      ? plural(counts.running, "check is running", "checks are running")
      : "",
  ].filter((part) => part !== "");
  if (counts.limited)
    parts.push(
      parts.length ? "some items may be missing" : "Some items may be missing",
    );
  return parts.length === 0
    ? "Nothing needs you right now."
    : `${parts.join(", ")}.`;
}

/**
 * The selected row: the copy of the item in `section` when it is listed
 * there, else its first copy (a URL names the item, not one of its rows);
 * -1 when the item is not listed.
 */
export function rowIndex(
  order: readonly InboxRow[],
  key: string,
  section?: InboxSectionId,
): number {
  if (section !== undefined) {
    const chosen = order.findIndex(
      (row) => row.key === key && row.section === section,
    );
    if (chosen >= 0) return chosen;
  }
  return order.findIndex((row) => row.key === key);
}

/**
 * The next item to decide after `key` leaves the list: the one after it, or
 * the one before it when it was the last; undefined when none is left.
 *
 * A refresh can remove the decided item before the Server's answer arrives.
 * `formerIndex`, where it last sat, then names its neighbour: the item that
 * followed it now sits there (or the last one, when it was last). Without it
 * the first item is next.
 */
export function nextToDecide(
  decide: readonly InboxRow[],
  key: string,
  formerIndex?: number,
): InboxRow | undefined {
  const index = decide.findIndex((row) => row.key === key);
  if (index >= 0) return decide[index + 1] ?? decide[index - 1];
  if (formerIndex === undefined || formerIndex < 0) return decide[0];
  return decide[Math.min(formerIndex, decide.length - 1)];
}
