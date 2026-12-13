/**
 * Owner-wide V3B lists. Checks, findings and pending decisions use Server
 * keysets, following every page sequentially. The shared project index also
 * follows all pages. Heads poll while visible; Reports resolves availability
 * only for its selected check page. Failed continuations keep their settled pages and
 * mark the result partial; no collection is silently capped at 50 records.
 */
import {
  hashKey,
  type Query,
  type QueryClient,
  type QueryKey,
  type UseQueryResult,
  useQueries,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { useCallback, useMemo } from "react";

import {
  type Audit,
  type ProjectFindingSummary,
  type FindingSeverity,
  type FindingState,
  type AuditReport,
  type AuditState,
  listOwnerFindings,
  listOwnerAudits,
} from "./audits";
import { usePublicAPI } from "./context";
import type { components, operations } from "./generated/public";
import { listProjects, type Project } from "./projects";
import { queryKeys } from "./query-keys";
import { loadReportAvailability } from "./report-availability";
import { REPORT_AUDIT_STATES } from "./states";
import { loadAllPages, type LoadedPages } from "./pages";
import { pollInterval } from "../app/polling";

/** Page size is enforced by the Server; collections have no fixed cap. */
export const CROSS_PROJECT_LIMITS = { pollMs: 20_000 } as const;
type AuditReportStatus = components["schemas"]["AuditReportStatus"];

/** Analyst verdict filter values the findings endpoint accepts. */
type FindingVerdictFilter = NonNullable<
  NonNullable<operations["listAuditFindings"]["parameters"]["query"]>["verdict"]
>;

/** A check and the project it belongs to. */
export interface CrossProjectCheck {
  project: Project;
  audit: Audit;
}

/** A possible issue (finding) with its check and project. */
export interface CrossProjectIssue {
  project: Project;
  finding: ProjectFindingSummary;
}

/** A check's report with the check and project. */
export interface CrossProjectReport extends CrossProjectCheck {
  report: Pick<AuditReport, "status">;
}

/**
 * A read that failed, by `scope`: a refresh of the project index (its last
 * page stays listed), one project's checks, or one read about one check.
 * `projectId` and `auditId` are set where the scope has them.
 */
export type CrossProjectError =
  | {
      scope: "index";
      projectId?: undefined;
      auditId?: undefined;
      error: Error;
    }
  | { scope: "list"; projectId?: undefined; auditId?: undefined; error: Error }
  | { scope: "project"; projectId: string; auditId?: undefined; error: Error }
  | { scope: "check"; projectId: string; auditId: string; error: Error };

/** Completeness and loading state shared by every cross-project list. */
interface CrossProjectStatus {
  /** A bounded read had more records than it returned. */
  truncated: boolean;
  /** Some read failed; everything else is still listed. */
  partial: boolean;
  /** The failed reads behind `partial`. */
  errors: CrossProjectError[];
  /** A required list failed before any page could be listed. */
  error: Error | null;
  /** Some read has not settled yet; what has settled is already listed. */
  isPending: boolean;
  /**
   * Refetches the project index and check pages now, and every per-check
   * read that failed. Per-check reads with data are pinned to their check's
   * revision and are not refetched.
   */
  refetch: () => Promise<void>;
}

// The project index and the check pages: polled while the page is visible.
const POLLED = {
  staleTime: CROSS_PROJECT_LIMITS.pollMs,
  refetchInterval: pollInterval<LoadedPages<unknown>>({
    interval: CROSS_PROJECT_LIMITS.pollMs,
    readError: (data) => data.error,
  }),
  refetchIntervalInBackground: false,
  refetchOnWindowFocus: false,
  retry: false,
} as const;
// Finishing and ended checks can have a report.
const REPORT_CHECK_STATES = REPORT_AUDIT_STATES;

// Possible issues that need a review: never decided, reopened, or assessed
// again since the last decision. Every other state carries a decision or
// waits for evidence.

const DEFAULT_REPORT_STATUSES: readonly AuditReportStatus[] = ["ready"];

/** A stable cache key for a filter list: sorted, unique, comma-joined. */
function filterKey(values: readonly string[] | undefined): string {
  return values === undefined ? "" : [...new Set(values)].sort().join(",");
}

function filterValues<T extends string>(key: string): T[] {
  return key === "" ? [] : (key.split(",") as T[]);
}

/** No filter values means one unfiltered read. */
function orUnfiltered<T>(values: T[]): (T | undefined)[] {
  return values.length === 0 ? [undefined] : values;
}

function time(value: string): number {
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : Number.NEGATIVE_INFINITY;
}

function newestFirst(left: string, right: string): number {
  const a = time(left);
  const b = time(right);
  return a === b ? 0 : a > b ? -1 : 1;
}

function byText(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

function newerCheck(left: CrossProjectCheck, right: CrossProjectCheck) {
  return (
    newestFirst(left.audit.updatedAt, right.audit.updatedAt) ||
    newestFirst(left.audit.createdAt, right.audit.createdAt) ||
    byText(left.project.projectId, right.project.projectId)
  );
}

function newerIssue(left: CrossProjectIssue, right: CrossProjectIssue) {
  return (
    newestFirst(left.finding.createdAt, right.finding.createdAt) ||
    newestFirst(left.finding.updatedAt, right.finding.updatedAt) ||
    byText(left.project.projectId, right.project.projectId) ||
    byText(left.finding.findingId, right.finding.findingId)
  );
}

/**
 * The check revision a per-check read's key ends with; undefined for the
 * polled heads (project index, check pages), whose keys end otherwise.
 */
function checkRevisionOf(key: QueryKey): number | undefined {
  const last = key.at(-1);
  return typeof last === "number" ? last : undefined;
}

function useCrossProjectRefetch(): () => Promise<void> {
  const queryClient = useQueryClient();
  return useCallback(async () => {
    await queryClient.refetchQueries({
      queryKey: queryKeys.crossProject.all,
      type: "active",
      // The heads, and per-check reads that failed: one with data is pinned
      // to its revision, and a loading one is already on its way.
      predicate: (query) =>
        checkRevisionOf(query.queryKey) === undefined ||
        query.state.status === "error",
    });
  }, [queryClient]);
}

/**
 * Refreshes the cross-project lists after a decision or any other mutation.
 * The polled heads (project index, check pages) are invalidated and the
 * mounted ones refetch at once. Per-check reads follow from there: the
 * mutation advanced the changed check's revision, so its reads move to a new
 * key, while the reads of unchanged checks keep their data.
 */
export async function invalidateCrossProject(
  queryClient: QueryClient,
): Promise<void> {
  await queryClient.invalidateQueries({
    queryKey: queryKeys.crossProject.all,
    predicate: (query) => checkRevisionOf(query.queryKey) === undefined,
  });
}

/**
 * The project index. `partial`: the latest refresh failed and the last page
 * read is still listed; `errors` then holds that failure (scope "index").
 * `error`: the index failed and there is no earlier page to list.
 */
export interface ProjectsIndex extends CrossProjectStatus {
  /** Ordinary Projects, newest first; deletion is hidden unless requested. */
  projects: Project[];
  isFetching: boolean;
}

const NO_PROJECTS: Project[] = [];
const NO_ERRORS: CrossProjectError[] = [];

/** Every ordinary Project, polled while visible. */
export function useProjectsIndex(
  options: { enabled?: boolean; includeDeleting?: boolean } = {},
): ProjectsIndex {
  const api = usePublicAPI();
  const refetch = useCrossProjectRefetch();
  const { data, error, isPending, isFetching } = useQuery({
    queryKey: queryKeys.crossProject.projects,
    queryFn: ({ signal }) =>
      loadAllPages(
        (cursor) =>
          listProjects(
            api,
            {
              kind: "project",
              ...(cursor === undefined ? {} : { cursor }),
            },
            signal,
          ),
        { signal },
      ),
    enabled: options.enabled ?? true,
    ...POLLED,
    refetchInterval:
      options.includeDeleting === true
        ? pollInterval<LoadedPages<Project>>({
            interval: 1_000,
            settled: (page) =>
              !page.items.some((project) => project.lifecycle === "deleting"),
            settledInterval: CROSS_PROJECT_LIMITS.pollMs,
            readError: (page) => page.error,
          })
        : POLLED.refetchInterval,
  });
  return useMemo(() => {
    const failure = error ?? data?.error ?? null;
    return {
      projects:
        data?.items.filter(
          (project) =>
            project.kind === "project" &&
            (options.includeDeleting === true ||
              project.lifecycle !== "deleting"),
        ) ?? NO_PROJECTS,
      truncated: data?.truncated ?? false,
      partial: failure !== null,
      errors:
        failure === null
          ? NO_ERRORS
          : [{ scope: "index" as const, error: failure }],
      error: data === undefined ? error : null,
      isPending,
      isFetching,
      refetch,
    };
  }, [data, error, isPending, isFetching, refetch, options.includeDeleting]);
}

interface AllChecksOptions {
  /** Checks in these states; omitted or empty means every state. Server-filtered. */
  states?: readonly AuditState[];
  /** False keeps every read idle (and `isPending` true). */
  enabled?: boolean;
}

export interface AllChecks extends CrossProjectStatus {
  /** Checks newest first by last update, then by creation. */
  checks: CrossProjectCheck[];
}

/** Checks across all active Projects; state filters run on the Server. */
export function useAllChecks(options: AllChecksOptions = {}): AllChecks {
  const enabled = options.enabled ?? true;
  const stateKey = filterKey(options.states);
  const api = usePublicAPI();
  const index = useProjectsIndex({ enabled });
  const query = useQuery({
    queryKey: queryKeys.crossProject.ownerAudits(stateKey),
    queryFn: ({ signal }) =>
      loadAllPages(
        (cursor) =>
          listOwnerAudits(
            api,
            {
              ...(stateKey === "" ? {} : { state: stateKey }),
              ...(cursor === undefined ? {} : { cursor }),
            },
            signal,
          ),
        { signal },
      ),
    enabled,
    ...POLLED,
  });
  return useMemo(() => {
    const projects = new Map(
      index.projects.map((project) => [project.projectId, project]),
    );
    const seen = new Set<string>();
    const checks: CrossProjectCheck[] = [];
    for (const audit of query.data?.items ?? []) {
      const project = projects.get(audit.projectId);
      if (project === undefined || seen.has(audit.auditId)) continue;
      seen.add(audit.auditId);
      checks.push({ project, audit });
    }
    checks.sort(newerCheck);
    const failure = query.error ?? query.data?.error ?? null;
    const errors: CrossProjectError[] =
      failure === null
        ? index.errors
        : [...index.errors, { scope: "list", error: failure }];
    return {
      checks,
      // Checks of Projects past a truncated index are left out too.
      truncated: index.truncated || (query.data?.truncated ?? false),
      partial: index.partial || failure !== null,
      errors,
      error: index.error ?? (query.data === undefined ? query.error : null),
      isPending: index.isPending || query.isPending,
      refetch: index.refetch,
    };
  }, [index, query.data, query.error, query.isPending]);
}

/** One read about one check, keyed by the check's revision. */
interface CheckRead<T> {
  check: CrossProjectCheck;
  /** Key prefix; the check revision is appended as the last element. */
  key: QueryKey;
  load: (signal: AbortSignal) => Promise<T>;
}

interface SettledRead<T> {
  check: CrossProjectCheck;
  data: T;
}

interface CheckReads<R> {
  merged: R;
  errors: CrossProjectError[];
  pending: boolean;
}

interface CachedRevision {
  revision: number;
  data: unknown;
}

/**
 * The newest cached revision that has data, of every per-check read, by the
 * hash of its key prefix (the key without the revision). One pass over the
 * cache.
 */
export function cachedRevisions(queryClient: QueryClient, scope: QueryKey) {
  const newest = new Map<string, CachedRevision>();
  for (const query of queryClient
    .getQueryCache()
    .findAll({ queryKey: scope })) {
    const revision = checkRevisionOf(query.queryKey);
    const data: unknown = query.state.data;
    if (revision === undefined || data === undefined) continue;
    const prefix = hashKey(query.queryKey.slice(0, -1));
    const known = newest.get(prefix);
    if (known === undefined || revision > known.revision)
      newest.set(prefix, { revision, data });
  }
  return <T>(prefix: QueryKey) =>
    newest.get(hashKey(prefix))?.data as T | undefined;
}

function useCheckReads<T, R>(
  reads: readonly CheckRead<T>[],
  enabled: boolean,
  merge: (settled: SettledRead<T>[]) => R,
): CheckReads<R> {
  const queryClient = useQueryClient();
  const queries = useMemo(() => {
    // Looked up once per change of the reads, not on every render: the
    // previous revision of a check stays listed while its new one loads.
    const previous =
      reads.length === 0
        ? undefined
        : cachedRevisions(queryClient, queryKeys.crossProject.all);
    return reads.map((read) => {
      const placeholder = previous?.<T>(read.key);
      return {
        queryKey: [...read.key, read.check.audit.revision],
        queryFn: ({ signal }: { signal: AbortSignal }) => read.load(signal),
        enabled,
        // A revision of a check never changes, so a read that has data is
        // never refetched: not on mount, invalidation or refresh. A read
        // without data (failed, or not loaded yet) can still be fetched.
        staleTime: (query: Query<T, Error, T, QueryKey>) =>
          query.state.data === undefined ? 0 : ("static" as const),
        refetchInterval: pollInterval<T>({
          interval: CROSS_PROJECT_LIMITS.pollMs,
          settled: () => true,
        }),
        refetchIntervalInBackground: false,
        refetchOnWindowFocus: false,
        retry: false,
        ...(placeholder === undefined ? {} : { placeholderData: placeholder }),
      };
    });
  }, [enabled, queryClient, reads]);
  const combine = useCallback(
    (results: UseQueryResult<T>[]): CheckReads<R> => {
      const settled: SettledRead<T>[] = [];
      const errors: CrossProjectError[] = [];
      let pending = false;
      results.forEach((result, position) => {
        const read = reads[position];
        if (read === undefined) return;
        if (result.isPending) pending = true;
        if (result.isError)
          errors.push({
            scope: "check",
            projectId: read.check.project.projectId,
            auditId: read.check.audit.auditId,
            error: result.error,
          });
        if (result.data !== undefined)
          settled.push({ check: read.check, data: result.data });
      });
      return { merged: merge(settled), errors, pending };
    },
    [merge, reads],
  );
  return useQueries({ queries, combine });
}

function statusOf(
  checks: CrossProjectStatus,
  reads: CheckReads<unknown>,
  truncated: boolean,
): CrossProjectStatus {
  return {
    truncated: checks.truncated || truncated,
    partial: checks.partial || reads.errors.length > 0,
    errors:
      reads.errors.length === 0
        ? checks.errors
        : [...checks.errors, ...reads.errors],
    error: checks.error,
    isPending: checks.isPending || reads.pending,
    refetch: checks.refetch,
  };
}

interface PossibleIssuesOptions {
  /** Unassessed or explicitly reopened canonical Findings across the owner’s Projects. */
  needsReview?: boolean;
  /**
   * Only possible issues in these states; omit (or pass none) for every
   * state. Filtered by the Server: one read per check and state (and
   * verdict and severity), so each filter combination follows every global page.
   */
  states?: readonly FindingState[];
  /**
   * Only possible issues with these analyst verdicts ("needs_review" means no
   * effective decision); filtered by the Server like `states`.
   */
  verdicts?: readonly FindingVerdictFilter[];
  /**
   * Filter by analyst severity when set, otherwise producer suggestion.
   * Suggestions remain labelled separately from analyst assessments.
   */
  severities?: readonly FindingSeverity[];
  /** False keeps every read idle (and `isPending` true). */
  enabled?: boolean;
}

export interface AllPossibleIssues extends CrossProjectStatus {
  /** Matching possible issues from every owner-wide page, newest first. */
  issues: CrossProjectIssue[];
  /** Number of listed matches; a partial collection is a lower bound. */
  total: number | undefined;
}

interface MergedIssues {
  issues: CrossProjectIssue[];
  /** A finding list stopped at the page cap. */
  truncated: boolean;
  total: number;
}

interface FindingFilter {
  state: FindingState | undefined;
  verdict: FindingVerdictFilter | undefined;
  severity: FindingSeverity | undefined;
}

/** One Server filter combination per read; suggested severity can filter unsettled records. */
function findingFilters(
  stateKey: string,
  verdictKey: string,
  severityKey: string,
): FindingFilter[] {
  const states = orUnfiltered(filterValues<FindingState>(stateKey));
  const verdicts = orUnfiltered(filterValues<FindingVerdictFilter>(verdictKey));
  const severities = orUnfiltered(filterValues<FindingSeverity>(severityKey));
  return states.flatMap((state) =>
    verdicts.flatMap((verdict) =>
      severities.map((severity) => ({ state, verdict, severity })),
    ),
  );
}

function usePossibleIssueReads(options: PossibleIssuesOptions) {
  const enabled = options.enabled ?? true;
  const stateKey = filterKey(options.states);
  const verdictKey = filterKey(options.verdicts);
  const severityKey = filterKey(options.severities);
  const api = usePublicAPI();
  const checks = useProjectsIndex({ enabled });
  const needsReview = options.needsReview ?? false;
  const filters = useMemo(
    (): FindingFilter[] =>
      needsReview
        ? findingFilters(stateKey, filterKey(["needs_review"]), severityKey)
        : findingFilters(stateKey, verdictKey, severityKey),
    [stateKey, verdictKey, severityKey, needsReview],
  );
  const queries = useMemo(
    () =>
      filters.map(({ state, verdict, severity }) => ({
        queryKey: queryKeys.crossProject.ownerFindings(
          state ?? null,
          verdict ?? null,
          severity ?? null,
        ),
        queryFn: ({ signal }: { signal: AbortSignal }) =>
          loadAllPages(
            (cursor) =>
              listOwnerFindings(
                api,
                {
                  ...(state === undefined ? {} : { state }),
                  ...(verdict === undefined ? {} : { verdict }),
                  ...(severity === undefined ? {} : { severity }),
                  ...(cursor === undefined ? {} : { cursor }),
                },
                signal,
              ),
            { signal },
          ),
        enabled,
        ...POLLED,
      })),
    [api, enabled, filters],
  );
  const combine = useCallback(
    (
      results: UseQueryResult<LoadedPages<ProjectFindingSummary>>[],
    ): CheckReads<MergedIssues> => {
      const byProject = new Map(
        checks.projects.map((project) => [project.projectId, project]),
      );
      const issues: CrossProjectIssue[] = [];
      const seen = new Set<string>();
      const errors: CrossProjectError[] = [];
      for (const result of results) {
        const failure = result.error ?? result.data?.error ?? null;
        if (failure !== null) errors.push({ scope: "list", error: failure });
        for (const finding of result.data?.items ?? []) {
          const project = byProject.get(finding.projectId);
          const key = `${finding.projectId}/${finding.findingId}`;
          if (project === undefined || seen.has(key)) continue;
          seen.add(key);
          issues.push({ project, finding });
        }
      }
      issues.sort(newerIssue);
      return {
        merged: {
          issues,
          truncated: results.some((result) => result.data?.truncated === true),
          total: issues.length,
        },
        errors,
        pending: results.some((result) => result.isPending),
      };
    },
    [checks.projects],
  );
  const findings = useQueries({ queries, combine });
  return { checks, findings };
}

/** Possible issues of every listed check that ran, newest first. */
export function useAllPossibleIssues(
  options: PossibleIssuesOptions = {},
): AllPossibleIssues {
  const { checks, findings } = usePossibleIssueReads(options);
  return useMemo(() => {
    const { issues, truncated, total } = findings.merged;
    const status = statusOf(checks, findings, truncated);
    return {
      ...status,
      issues,
      total: status.isPending || status.error !== null ? undefined : total,
    };
  }, [checks, findings]);
}

interface AllReportsOptions {
  /**
   * Report statuses to list. Omitted: the reports that exist (proposed and
   * ready). An empty list, like every empty filter here: every status.
   */
  statuses?: readonly AuditReportStatus[];
  /** False keeps every read idle (and `isPending` true). */
  enabled?: boolean;
  /** Scope before resolving any report availability. */
  projectId?: string | null;
  /** Inclusive UTC day boundary, applied before creating the window. */
  since?: number | undefined;
  /** Zero-based window of report-capable checks, not a global report count. */
  page?: number;
}

interface AllReports extends CrossProjectStatus {
  /** Reports in the order of their checks: newest check first. */
  reports: CrossProjectReport[];
  page: {
    index: number;
    size: number;
    count: number;
    totalChecks: number;
    hasNext: boolean;
  };
}

export const REPORT_WINDOW_SIZE = 20;

function reportMerger(statusKey: string) {
  const statuses = statusKey === "" ? undefined : new Set(statusKey.split(","));
  return (settled: SettledRead<Pick<AuditReport, "status"> | null>[]) => ({
    reports: settled.flatMap(({ check, data }): CrossProjectReport[] =>
      data !== null && (statuses === undefined || statuses.has(data.status))
        ? [{ project: check.project, audit: check.audit, report: data }]
        : [],
    ),
  });
}

/**
 * Reports of checks that are finishing, waiting for a decision or ended.
 * A report that is still pending or unavailable (including completed checks
 * whose results are retained with their tasks)
 * is not listed by default, and a missing report is not an error.
 */
export function useAllReports(options: AllReportsOptions = {}): AllReports {
  const enabled = options.enabled ?? true;
  const statusKey = filterKey(options.statuses ?? DEFAULT_REPORT_STATUSES);
  const api = usePublicAPI();
  const checks = useAllChecks({ states: REPORT_CHECK_STATES, enabled });
  const projectId = options.projectId ?? null;
  const requestedPage = options.page ?? 0;
  const since = options.since;
  const scoped = useMemo(
    () =>
      checks.checks
        .filter(
          ({ project, audit }) =>
            (projectId === null || project.projectId === projectId) &&
            (since === undefined ||
              Date.parse(audit.finishedAt ?? audit.updatedAt) >= since),
        )
        .sort((a, b) =>
          newestFirst(
            a.audit.finishedAt ?? a.audit.updatedAt,
            b.audit.finishedAt ?? b.audit.updatedAt,
          ),
        ),
    [checks.checks, projectId, since],
  );
  const count = Math.max(1, Math.ceil(scoped.length / REPORT_WINDOW_SIZE));
  const pageIndex = Math.min(Math.max(0, requestedPage), count - 1);
  const reads = useMemo(
    () =>
      scoped
        .slice(
          pageIndex * REPORT_WINDOW_SIZE,
          (pageIndex + 1) * REPORT_WINDOW_SIZE,
        )
        .map((check): CheckRead<Pick<AuditReport, "status"> | null> => ({
          check,
          key: queryKeys.crossProject.reportOf(check.audit.auditId),
          load: (signal) =>
            loadReportAvailability(api, check.audit.auditId, signal),
        })),
    [api, scoped, pageIndex],
  );
  const merge = useMemo(() => reportMerger(statusKey), [statusKey]);
  const reports = useCheckReads(reads, enabled && !checks.isPending, merge);
  return useMemo(
    () => ({
      ...statusOf(checks, reports, false),
      reports: reports.merged.reports,
      page: {
        index: pageIndex,
        size: REPORT_WINDOW_SIZE,
        count,
        totalChecks: scoped.length,
        hasNext: pageIndex + 1 < count,
      },
    }),
    [checks, reports, pageIndex, count, scoped.length],
  );
}

export interface InboxSummary {
  /**
   * Optional Project Finding annotations. Undefined until the count is known.
   */
  needsDecision: number | undefined;
  /**
   * Loaded Project Findings that have no analyst assessment or were reopened.
   * Their historical Audits may already be complete or deleted.
   */
  possibleIssues: number | undefined;
  /** Some read failed: the counts are lower bounds. */
  partial: boolean;
  /** Some bounded read was capped: the counts are lower bounds. */
  truncated: boolean;
}

/** Optional analyst annotations are the Inbox actions; Audit execution never waits for them. */
export function useInboxSummary(): InboxSummary {
  const { checks, findings } = usePossibleIssueReads({ needsReview: true });
  return useMemo(() => {
    const possibleIssues =
      checks.isPending || findings.pending || checks.error !== null
        ? undefined
        : findings.merged.total;
    return {
      needsDecision: possibleIssues,
      possibleIssues,
      partial: checks.partial || findings.errors.length > 0,
      truncated: checks.truncated || findings.merged.truncated,
    };
  }, [checks, findings]);
}
