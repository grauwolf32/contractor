import { auditPollInterval, type Audit } from "../../api/audits";
import { useLLMCost } from "../../app/llm-cost-query";
import { useCheckWorkspace } from "./workspace";

/** One workspace and one monetary read for the selected check, shared with its detailed panels. */
export function useCheckOutcome(audit: Audit) {
  const enabled = audit.state !== "draft" && audit.state !== "deleting";
  const workspace = useCheckWorkspace(audit, enabled);
  const cost = useLLMCost("audit", audit.auditId, {
    enabled,
    active: auditPollInterval([audit]) !== false,
    refreshKey: [
      audit.revision,
      audit.state,
      audit.outstandingRunCount,
      audit.collectionPending,
    ].join(":"),
  });
  const snapshot = workspace.data;
  const current =
    snapshot?.auditId === audit.auditId &&
    (snapshot.auditRevision >= audit.revision ||
      auditPollInterval([audit]) !== false) &&
    snapshot.executionState === audit.state;
  return {
    workspace,
    cost,
    outcome: {
      audit,
      snapshot:
        current && !workspace.isPlaceholderData && !workspace.isError
          ? snapshot
          : undefined,
      loading: workspace.isFetching && !workspace.isError,
      retry: () => void workspace.refetch(),
      spend: cost.isError ? undefined : cost.data,
      loadingCost: cost.isPending,
    },
  };
}
