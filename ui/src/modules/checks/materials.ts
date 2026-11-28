import { useInfiniteQuery } from "@tanstack/react-query";
import { useEffect, useMemo } from "react";
import type { ArtifactMetadata } from "../../api/artifacts";
import { usePublicAPI } from "../../api/context";
import { listProjectArtifacts } from "../../api/project-artifacts";
import { queryKeys } from "../../api/query-keys";
import { nextPageCursor } from "../../app/pagination";

const INITIAL_CURSOR = null as string | null;
// Existing inventory owner: at most four automatic pages, then explicit continuation.
const MATERIAL_AUTOLOAD_PAGES = 4;

export interface ProjectMaterials {
  /** Current materials read so far; undefined until the first page arrives. */
  items: ArtifactMetadata[] | undefined;
  /**
   * Every page is read, so a single format match is the only one. A failed
   * refresh keeps the pages read before, so it keeps this too.
   */
  complete: boolean;
  /** Pages are still being read on their own. */
  loading: boolean;
  /** More pages wait for "Load more materials". */
  hasMore: boolean;
  loadingMore: boolean;
  error: Error | null;
  /** The error came from reading a further page; the pages before it stay. */
  moreFailed: boolean;
  loadMore: () => void;
  /** Reads the failed page again, or every page after a failed refresh. */
  retry: () => void;
  retrying: boolean;
}

export function useProjectMaterials(
  projectId: string,
  enabled = true,
): ProjectMaterials {
  const api = usePublicAPI();
  const query = useInfiniteQuery({
    queryKey: queryKeys.projects.artifacts.picker(projectId),
    initialPageParam: INITIAL_CURSOR,
    queryFn: ({ pageParam, signal }) =>
      listProjectArtifacts(api, {
        projectId,
        signal,
        ...(pageParam === null ? {} : { cursor: pageParam }),
      }),
    getNextPageParam: (page) => nextPageCursor(page.page),
    enabled,
  });
  const {
    data,
    fetchNextPage,
    hasNextPage,
    isFetching,
    isError,
    isFetchNextPageError,
    refetch,
  } = query;
  const loadedPages = data?.pages.length ?? 0;
  const autoloading =
    enabled && hasNextPage && !isError && loadedPages < MATERIAL_AUTOLOAD_PAGES;
  // The page count is a dependency too: a fast page can finish before its
  // fetching state is ever rendered, which alone would not re-run the effect.
  useEffect(() => {
    if (autoloading && !isFetching) void fetchNextPage();
  }, [autoloading, fetchNextPage, isFetching, loadedPages]);
  const items = useMemo(
    () => data?.pages.flatMap((page) => page.items),
    [data],
  );
  return {
    items,
    // From the pages read, not the query status: a failed refresh (on mount,
    // reconnect or invalidation) keeps them, and with them the attachments.
    complete: data !== undefined && !hasNextPage && !isFetchNextPageError,
    loading: query.isPending || autoloading,
    hasMore: hasNextPage && !autoloading && !isError,
    loadingMore: query.isFetchingNextPage,
    error: query.error,
    moreFailed: isFetchNextPageError,
    loadMore: () => void fetchNextPage(),
    retry: () => void (isFetchNextPageError ? fetchNextPage() : refetch()),
    retrying: isFetching,
  };
}
