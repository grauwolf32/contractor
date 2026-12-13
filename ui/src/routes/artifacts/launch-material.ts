import { useQuery } from "@tanstack/react-query";
import type { ExactArtifactRef } from "../../api/artifacts";
import { usePublicAPI } from "../../api/context";
import { getProjectArtifactMetadata } from "../../api/project-artifacts";
import { queryKeys } from "../../api/query-keys";
import { projectPath, startCheckPath } from "../projects/project-sections";

export function materialLaunchPaths(projectId: string, ref: ExactArtifactRef) {
  const params = new URLSearchParams({
    material: ref.name,
    namespace: ref.namespace,
    revision: ref.revision,
  });
  return {
    check: `${startCheckPath(projectId)}&${params}`,
    workflow: `${projectPath(projectId, "workflows")}?${params}`,
  };
}

export function exactMaterialQuery(
  api: ReturnType<typeof usePublicAPI>,
  projectId: string,
  ref: ExactArtifactRef,
) {
  return {
    queryKey: queryKeys.projects.artifacts.metadata(
      projectId,
      ref.namespace,
      ref.name,
      ref.revision,
    ),
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      getProjectArtifactMetadata(api, { projectId, ...ref, signal }),
    retry: false,
  };
}

export function useLaunchMaterial(projectId: string, params: URLSearchParams) {
  const api = usePublicAPI();
  const ref = {
    name: params.get("material") ?? "",
    namespace: params.get("namespace") ?? "",
    revision: params.get("revision") ?? "",
  };
  const enabled = params.has("material");
  const query = useQuery({
    ...exactMaterialQuery(api, projectId, ref),
    enabled,
  });
  return enabled ? query : undefined;
}
