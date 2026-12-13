/**
 * Reads behind the Start page: the project, the published check types with
 * the details of their preferred versions, and the project's current
 * materials.
 */
import {
  type UseQueryResult,
  useInfiniteQuery,
  useQueries,
  useQuery,
} from "@tanstack/react-query";
import { useMemo } from "react";

import {
  getAuditProfile,
  listAuditProfiles,
  type AuditProfile,
} from "../../../api/audits";
import { usePublicAPI } from "../../../api/context";
import { getProject } from "../../../api/projects";
import { queryKeys } from "../../../api/query-keys";
import { nextPageCursor } from "../../../api/pages";
import {
  groupFamilies,
  groupRows,
  type CheckTypeFamily,
  type CheckTypeRow,
} from "./check-types";

const INITIAL_CURSOR = null as string | null;

// A check type version does not change once published.
const PROFILE_DETAIL_STALE_MS = 5 * 60_000;

export function useProject(projectId: string) {
  const api = usePublicAPI();
  return useQuery({
    queryKey: queryKeys.projects.detail(projectId),
    queryFn: () => getProject(api, projectId),
  });
}

/** "name@version", the key of a check type version. */
export function versionKey(profile: Pick<AuditProfile, "ref">): string {
  return `${profile.ref.name}@${profile.ref.version}`;
}

interface DetailReads {
  profiles: AuditProfile[];
  settled: boolean;
}

// Stable, so the combined result keeps its identity while nothing changed.
function combineDetails(results: UseQueryResult<AuditProfile>[]): DetailReads {
  return {
    profiles: results.flatMap((result) =>
      result.data === undefined ? [] : [result.data],
    ),
    settled: results.every((result) => result.status !== "pending"),
  };
}

export interface CheckTypeCatalog {
  /** The paged list of published check types (every version). */
  query: ReturnType<typeof useProfilePages>;
  families: CheckTypeFamily[];
  rows: CheckTypeRow[];
  /**
   * Details (with workflows) of each family's preferred version that have
   * loaded, by versionKey. A failed detail read is left out.
   */
  details: ReadonlyMap<string, AuditProfile>;
  /** Every detail read has an answer (data or error). */
  detailsSettled: boolean;
}

function useProfilePages(enabled: boolean) {
  const api = usePublicAPI();
  return useInfiniteQuery({
    enabled,
    queryKey: [...queryKeys.auditProfiles.all, "pages"],
    initialPageParam: INITIAL_CURSOR,
    queryFn: ({ pageParam, signal }) =>
      listAuditProfiles(api, {
        signal,
        ...(pageParam === null ? {} : { cursor: pageParam }),
      }),
    getNextPageParam: (page) => nextPageCursor(page.page),
  });
}

export function useCheckTypeCatalog(pinned?: AuditProfile): CheckTypeCatalog {
  const api = usePublicAPI();
  const query = useProfilePages(pinned === undefined);
  const families = useMemo(
    () =>
      groupFamilies(
        pinned
          ? [pinned]
          : (query.data?.pages.flatMap((page) => page.items) ?? []),
      ),
    [query.data, pinned],
  );
  const rows = useMemo(() => groupRows(families), [families]);
  const reads = useQueries({
    queries: families.map(({ preferred }) => ({
      queryKey: queryKeys.auditProfiles.detail(
        preferred.ref.name,
        preferred.ref.version,
      ),
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        getAuditProfile(api, preferred.ref.name, preferred.ref.version, signal),
      staleTime: PROFILE_DETAIL_STALE_MS,
    })),
    combine: combineDetails,
  });
  const details = useMemo(
    () =>
      new Map(reads.profiles.map((profile) => [versionKey(profile), profile])),
    [reads.profiles],
  );
  return { query, families, rows, details, detailsSettled: reads.settled };
}

/** The exact profile version the form submits, with its workflows. */
export function useProfileDetail(
  profile: Pick<AuditProfile, "ref"> | undefined,
) {
  const api = usePublicAPI();
  const name = profile?.ref.name ?? "";
  const version = profile?.ref.version ?? "";
  return useQuery({
    queryKey: queryKeys.auditProfiles.detail(name, version),
    queryFn: ({ signal }) => getAuditProfile(api, name, version, signal),
    enabled: profile !== undefined,
    staleTime: PROFILE_DETAIL_STALE_MS,
  });
}
