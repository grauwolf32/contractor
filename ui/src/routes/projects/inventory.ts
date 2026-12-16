import { useQuery } from "@tanstack/react-query";
import { usePublicAPI } from "../../api/context";
import { loadCompletePages } from "../../api/pages";
import { listProjectArtifacts } from "../../api/project-artifacts";
import { queryKeys } from "../../api/query-keys";

export function useProjectArtifactInventory(projectId: string, enabled = true) {
  const api = usePublicAPI();
  return useQuery({
    enabled,
    queryKey: [...queryKeys.projects.artifacts.picker(projectId), "complete"],
    // Workflow matching needs every material; a partial list is refused.
    queryFn: ({ signal }) =>
      loadCompletePages(
        "The Project's material list",
        (cursor) =>
          listProjectArtifacts(api, {
            projectId,
            signal,
            ...(cursor === undefined ? {} : { cursor }),
          }),
        { signal },
      ),
  });
}
