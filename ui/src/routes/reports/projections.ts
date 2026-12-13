import { useQueries } from "@tanstack/react-query";
import {
  getReportWorkspace,
  getReportFindings,
  type Audit,
  type AuditWorkspace,
} from "../../api/audits";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { checkKeys } from "../../modules/checks/workspace";
import { reportTitle, type Report } from "./summary";

interface Source {
  audit: Audit;
  project: { name: string };
}
export function useProjections(
  sources: readonly Source[],
  selected?: { snapshot: AuditWorkspace | undefined; loading: boolean },
) {
  const api = usePublicAPI();
  const workspaces = useQueries({
    queries: selected
      ? []
      : sources.map(({ audit }) => ({
          queryKey: checkKeys.workspaceAt(audit.auditId, audit.revision),
          queryFn: ({ signal }: { signal: AbortSignal }) =>
            getReportWorkspace(api, audit.auditId, signal),
          staleTime: Infinity,
          retry: false,
        })),
  });
  const scopes = sources.map(({ audit, project }, i) => {
    const query = workspaces[i];
    const value =
      selected?.snapshot ??
      (query?.isError || query?.isPlaceholderData ? undefined : query?.data);
    const workspace =
      value?.auditId === audit.auditId &&
      value.auditRevision === audit.revision &&
      value.executionState === audit.state
        ? value
        : undefined;
    return {
      audit,
      project,
      workspace,
      waiting: selected?.loading ?? query?.isPending ?? false,
    };
  });
  const reviews = useQueries({
    queries: scopes.map(({ audit, workspace, waiting }) => ({
      queryKey: [
        ...queryKeys.audits.allFindings(audit.auditId),
        "reports",
        audit.revision,
      ],
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        getReportFindings(api, audit, signal),
      enabled: !waiting && workspace?.findings !== 0,
      staleTime: 30000,
      retry: false,
    })),
  });
  const rows = scopes.map(
    ({ audit, project, workspace, waiting }, i): Report => {
      const result = reviews[i]!;
      const empty = workspace?.findings === 0;
      const page = result.isError ? undefined : result.data;
      return {
        id: audit.auditId,
        project: audit.projectId,
        projectName: project.name,
        name: reportTitle(audit),
        date: audit.finishedAt ?? audit.updatedAt,
        gaps: workspace?.gaps,
        issues: empty ? [] : (page?.items ?? []),
        incomplete: !empty && (!page || page.error !== null || page.truncated),
        loading: waiting || (!empty && result.isPending),
      };
    },
  );
  return {
    rows,
    retry: () => {
      workspaces.forEach((q, i) => {
        if (!scopes[i]?.workspace) void q.refetch();
      });
      reviews.forEach((q, i) => {
        if (rows[i]?.incomplete) void q.refetch();
      });
    },
  };
}
