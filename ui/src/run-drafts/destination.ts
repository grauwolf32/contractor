import type { RunDraftIdentity } from "./memory";

/** Open the form owned by this exact retained draft, independent of its launcher. */
export function runDraftDestination(identity: RunDraftIdentity): string {
  const workflow = `${encodeURIComponent(identity.workflowName)}/${encodeURIComponent(identity.workflowVersion)}`;
  return identity.projectId === undefined
    ? `/catalog/workflows/${workflow}#workflow-run-setup`
    : `/projects/${encodeURIComponent(identity.projectId)}/workflows/${workflow}/run`;
}
