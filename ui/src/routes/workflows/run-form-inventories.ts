import { useProjectArtifactInventory } from "../projects/inventory";
import {
  useInfiniteQuery,
  useQuery,
  type QueryKey,
} from "@tanstack/react-query";
import { useMemo } from "react";

import { listArtifacts, type ArtifactMetadata } from "../../api/artifacts";
import { usePublicAPI } from "../../api/context";
import type { components } from "../../api/generated/public";
import { listAllRuntimeLabels, listRuntimeLabels } from "../../api/operations";
import { listProjectArtifacts } from "../../api/project-artifacts";
import { queryKeys } from "../../api/query-keys";
import type { WorkflowResource } from "../../api/workflows";
import { nextPageCursor } from "../../api/pages";
import { artifactOptionKey } from "../../run-drafts/validation";

interface CursorPage<T> {
  items: T[];
  page: components["schemas"]["PageInfo"];
}

/**
 * The pages of a picker list read so far; LoadMoreButton reads the next
 * one. Disabled lists read nothing until `enabled`.
 */
function usePickerPages<T>(
  queryKey: QueryKey,
  list: (request: {
    cursor?: string;
    signal?: AbortSignal;
  }) => Promise<CursorPage<T>>,
  enabled = true,
) {
  const query = useInfiniteQuery({
    queryKey,
    initialPageParam: null as string | null,
    queryFn: ({ pageParam, signal }) =>
      list(pageParam === null ? { signal } : { cursor: pageParam, signal }),
    getNextPageParam: (page) => nextPageCursor(page.page),
    enabled,
  });
  const items = useMemo(
    () => query.data?.pages.flatMap((page) => page.items) ?? [],
    [query.data],
  );
  return { query, items };
}

/**
 * The choices of a Run form: each input uses the library or the
 * Project's materials (with the revisions this draft already knows), and,
 * once their disclosure opens, Runtime labels.
 */
export function useRunFormInventories({
  projectId,
  inputs,
  knownArtifacts,
  runtimeOptionsOpen,
  requireMCP,
}: {
  projectId: string | undefined;
  inputs: WorkflowResource["inputs"];
  knownArtifacts: Readonly<Record<string, readonly ArtifactMetadata[]>>;
  runtimeOptionsOpen: boolean;
  requireMCP: boolean;
}) {
  const api = usePublicAPI();
  const hasProjectInputs =
    projectId !== undefined &&
    Object.values(inputs).some((slot) => slot.sourceScope !== "user");
  const hasUserInputs = Object.values(inputs).some(
    (slot) => projectId === undefined || slot.sourceScope === "user",
  );
  const userArtifacts = usePickerPages(
    queryKeys.artifacts.picker,
    (request) => listArtifacts(api, request),
    hasUserInputs,
  );
  const full =
    hasProjectInputs && Object.values(inputs).some((slot) => slot.materialSet);
  const inventory = useProjectArtifactInventory(projectId ?? "", full);
  const pagedProjectArtifacts = usePickerPages(
    projectId === undefined
      ? queryKeys.artifacts.picker
      : queryKeys.projects.artifacts.picker(projectId),
    (request) =>
      projectId === undefined
        ? listArtifacts(api, request)
        : listProjectArtifacts(api, { projectId, ...request }),
    hasProjectInputs && !full,
  );
  const projectArtifacts = full
    ? {
        items: inventory.isError ? [] : (inventory.data ?? []),
        query: inventory,
      }
    : pagedProjectArtifacts;
  const pagedLabels = usePickerPages(
    queryKeys.operations.runtimeLabels.picker,
    (request) => listRuntimeLabels(api, request),
    runtimeOptionsOpen && !requireMCP,
  );
  // MCP needs the complete label set. Only an ordinary picker can use
  // incremental pages, which live under a different cache key.
  const completeLabels = useQuery({
    queryKey: queryKeys.operations.runtimeLabels.list(),
    queryFn: ({ signal }) => listAllRuntimeLabels(api, { signal }),
    enabled: requireMCP,
  });
  const labels = requireMCP ? completeLabels.data?.items : pagedLabels.items;

  // Retained metadata belongs to the input's scope, even if another scope
  // contains the same exact ref key. A missing loaded page does not drop it.
  const inputInventories = useMemo(() => {
    const knownUser: ArtifactMetadata[] = [];
    const knownProject: ArtifactMetadata[] = [];
    for (const [name, slot] of Object.entries(inputs)) {
      const retained =
        projectId === undefined || slot.sourceScope === "user"
          ? knownUser
          : knownProject;
      retained.push(...(knownArtifacts[name] ?? []));
    }
    return Object.fromEntries(
      Object.entries(inputs).map(([name, slot]) => {
        const inputProjectId =
          slot.sourceScope === "user" ? undefined : projectId;
        const items =
          inputProjectId === undefined
            ? userArtifacts.items
            : projectArtifacts.items;
        const retained =
          inputProjectId === undefined ? knownUser : knownProject;
        const artifactMap = new Map(
          [...items, ...retained].map((metadata) => [
            artifactOptionKey(metadata.artifact),
            metadata,
          ]),
        );
        return [
          name,
          {
            projectId: inputProjectId,
            artifactInventory:
              inputProjectId === undefined
                ? userArtifacts.query
                : projectArtifacts.query,
            artifacts: Array.from(artifactMap.values()),
            artifactMap,
          },
        ];
      }),
    );
  }, [
    inputs,
    projectId,
    userArtifacts.items,
    userArtifacts.query,
    projectArtifacts.items,
    projectArtifacts.query,
    knownArtifacts,
  ]);
  const explicitRuntimeLabels = useMemo(
    () =>
      (labels ?? [])
        .filter((binding) => binding.label !== "default")
        .sort((left, right) => left.label.localeCompare(right.label)),
    [labels],
  );
  const defaultRuntimeConfig = useMemo(
    () => labels?.find((binding) => binding.label === "default"),
    [labels],
  );

  return {
    inputs: inputInventories,
    artifactInventories: [
      ...(hasProjectInputs
        ? [{ projectId, query: projectArtifacts.query }]
        : []),
      ...(hasUserInputs
        ? [{ projectId: undefined, query: userArtifacts.query }]
        : []),
    ],
    artifactsPending:
      (hasProjectInputs &&
        (projectArtifacts.query.isPending || (full && inventory.isError))) ||
      (hasUserInputs && userArtifacts.query.isPending),
    runtimeLabelInventory: requireMCP ? completeLabels : pagedLabels.query,
    runtimeLabels: explicitRuntimeLabels,
    defaultRuntimeConfig,
  };
}

export type RunFormInventories = ReturnType<typeof useRunFormInventories>;
