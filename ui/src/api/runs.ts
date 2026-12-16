import { getSharedConfig } from "./shared-config";
import { RESOURCE_ID, schemaLimit, stringRule } from "./contract";
import { isStateIn, TERMINAL_RUN_STATES } from "./states";
import {
  ARTIFACT_NAME_PATTERN,
  ARTIFACT_PAGE_SIZE,
  ARTIFACT_REVISION_PATTERN,
  downloadExactArtifact,
  previewExactArtifact,
  requireRequestedMetadata,
  type ArtifactDetailRequest,
  type ArtifactMetadata,
  type ArtifactPage,
  type DownloadedArtifact,
} from "./artifacts";
import type { PublicAPI } from "./client";
import {
  invalidAPIResponse,
  PublicAPIError,
  publicAPIError,
  requireData,
} from "./error";
import type { components } from "./generated/public";
import { consistentAllocationResourceSummary } from "./performance";
import {
  canonicalOrder,
  canonicalRunRuntimeConfiguration,
  canonicalStageRuntimeConfiguration,
} from "./runtime-configuration";
import {
  normalizeRunMetadataLabelSelectors,
  type RunMetadataLabelSelector,
} from "./run-metadata-labels";

export const RUN_PAGE_SIZE = 50;
// Run and Stage execution IDs are public ResourceIds.
export const RUN_ID_PATTERN = RESOURCE_ID;
export { RUN_STATES, TERMINAL_RUN_STATES } from "./states";

export type WorkflowRunState = components["schemas"]["WorkflowRunState"];
export type WorkflowRunLifecycle =
  components["schemas"]["WorkflowRunLifecycle"];
export type RunPage = components["schemas"]["RunPage"];
export type RunStatus = components["schemas"]["RunStatus"];
export type RunSummary = components["schemas"]["RunSummary"];
export type StageAttempt = components["schemas"]["StageAttempt"];
export type StageTransition = components["schemas"]["StageTransition"];
export type PlannerPlan = components["schemas"]["PlannerPlan"];
type CancelRunResponse = components["schemas"]["CancelRunResponse"];
type ArtifactLineagePage = components["schemas"]["ArtifactLineagePage"];
export type RunRepeatDraftResponse =
  components["schemas"]["RunRepeatDraftResponse"];

export interface RunPageRequest {
  scope?: components["parameters"]["DiscoveryScope"] | "all";
  state?: WorkflowRunState;
  lifecycle?: WorkflowRunLifecycle;
  cursor?: string;
  labelSelectors?: readonly RunMetadataLabelSelector[];
}

interface RunArtifactPageRequest {
  runId: string;
  namespace?: string;
  cursor?: string;
}

interface RunArtifactDetailRequest extends ArtifactDetailRequest {
  runId: string;
}

export async function answerHumanInput(
  api: PublicAPI,
  runId: string,
  reply: components["schemas"]["HumanInputReply"],
  key: string,
  signal: AbortSignal,
) {
  requireRunID(runId);
  requireRunID(reply.requestId);
  const result = await api.request((client) =>
    client.POST("/v1/runs/{runId}/input", {
      params: { path: { runId }, header: { "Idempotency-Key": key } },
      signal,
      body: reply,
    }),
  );
  const accepted = requireData(result);
  if (accepted.requestId !== reply.requestId)
    throw invalidRunResponse(result.response.status);
  return accepted;
}

export async function resumeRun(
  api: PublicAPI,
  runId: string,
  stageExecutionId: string,
): Promise<void> {
  requireRunID(runId);
  requireRunID(stageExecutionId);
  const result = await api.request((client) =>
    client.POST("/v1/runs/{runId}/resume", {
      params: { path: { runId } },
      body: { stageExecutionId },
    }),
  );
  const value = requireData(result);
  // The Server answers for the Run and Stage execution it was asked to resume.
  if (
    value.runId !== runId ||
    value.sourceStageExecutionId !== stageExecutionId
  ) {
    throw invalidRunResponse(result.response.status);
  }
}

function requireRunID(runId: string): void {
  if (!RUN_ID_PATTERN.test(runId)) {
    throw new TypeError("Run ID is invalid");
  }
}

function requireArtifactIdentity(namespace: string, name: string): void {
  if (
    !ARTIFACT_NAME_PATTERN.test(namespace) ||
    !ARTIFACT_NAME_PATTERN.test(name)
  ) {
    throw new TypeError("Run Artifact identity is invalid");
  }
}

function requireRevision(revision: string): void {
  if (!ARTIFACT_REVISION_PATTERN.test(revision)) {
    throw new TypeError("Run Artifact revision is invalid");
  }
}

function invalidRunResponse(status: number): PublicAPIError {
  return invalidAPIResponse(status, "Server returned an invalid Run response");
}

function runArtifactPath(
  runId: string,
  namespace: string,
  name: string,
): string {
  requireRunID(runId);
  requireArtifactIdentity(namespace, name);
  return `/v1/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(namespace)}/${encodeURIComponent(name)}`;
}

function exactRevisionQuery(revision: string): string {
  requireRevision(revision);
  return `?revision=${encodeURIComponent(revision)}`;
}

export function isTerminalRunState(state: WorkflowRunState): boolean {
  return isStateIn(TERMINAL_RUN_STATES, state);
}

export function defaultRunScope(
  selectors: readonly RunMetadataLabelSelector[],
) {
  return selectors.some(
    ({ key, value }) => key === "purpose" && value === "eval",
  )
    ? "eval"
    : "project";
}

export async function listRuns(
  api: PublicAPI,
  request: RunPageRequest = {},
  signal?: AbortSignal,
): Promise<RunPage> {
  const labelSelectors = normalizeRunMetadataLabelSelectors(
    request.labelSelectors ?? [],
    (await getSharedConfig(api)).limits,
  );
  const scope = request.scope ?? defaultRunScope(labelSelectors);
  const result = await api.request((client) =>
    client.GET("/v1/runs", {
      ...(signal === undefined ? {} : { signal }),
      params: {
        query: {
          limit: RUN_PAGE_SIZE,
          // Unlike the analytics endpoints, the inventory combines both scopes by omission.
          ...(scope === "all" ? {} : { scope }),
          ...(request.state === undefined ? {} : { state: request.state }),
          ...(request.lifecycle === undefined
            ? {}
            : { lifecycle: request.lifecycle }),
          ...(request.cursor === undefined ? {} : { cursor: request.cursor }),
          ...(labelSelectors.length === 0
            ? {}
            : {
                label: labelSelectors.map(
                  ({ key, value }) => `${key}=${value}`,
                ),
              }),
        },
      },
    }),
  );
  return requireData(result);
}

export async function getRun(
  api: PublicAPI,
  runId: string,
  signal?: AbortSignal,
): Promise<RunStatus> {
  requireRunID(runId);
  const result = await api.request((client) =>
    client.GET("/v1/runs/{runId}", {
      ...(signal === undefined ? {} : { signal }),
      params: { path: { runId } },
    }),
  );
  const run = requireData(result);
  if (
    // The Server answers for the requested Run.
    run.runId !== runId ||
    (run.awaiting_input === true) !== (run.humanInput !== undefined) ||
    (run.humanInput !== undefined &&
      (run.state !== "running" ||
        run.inputAcceptance !== undefined ||
        // A held author remains active while the request reserves a future wait ID.
        !run.activeStageExecutionId ||
        !run.humanInput.requestId)) ||
    // Runtime labels and pins are in the Server's canonical order.
    !canonicalOrder(run.runtimeLabels) ||
    !canonicalRunRuntimeConfiguration(run.runtimeConfiguration) ||
    run.attempts.some(
      (attempt) =>
        (attempt.runtimeConfiguration !== undefined &&
          !canonicalStageRuntimeConfiguration(attempt.runtimeConfiguration)) ||
        // A resource summary describes the attempt that carries it.
        (attempt.resources ?? []).some(
          (resource) =>
            resource.runId !== run.runId ||
            resource.stageExecutionId !== attempt.stageExecutionId ||
            resource.stage !== attempt.stage ||
            resource.outcome !== attempt.state ||
            !consistentAllocationResourceSummary(resource),
        ),
    )
  ) {
    throw invalidRunResponse(result.response.status);
  }
  return run;
}

export async function getRunRepeatDraft(
  api: PublicAPI,
  runId: string,
): Promise<RunRepeatDraftResponse> {
  requireRunID(runId);
  const result = await api.request((client) =>
    client.GET("/v1/runs/{runId}/repeat-draft", {
      params: { path: { runId } },
    }),
  );
  const repeat = requireData(result);
  const draft = repeat.draft;
  if (
    // The draft repeats the requested Run.
    repeat.sourceRunId !== runId ||
    // Audit-managed Runs never offer a draft; an ordinary Run without one
    // says why with a blocking notice.
    (repeat.authority === "audit-managed" && draft !== undefined) ||
    (repeat.authority === "ordinary" &&
      draft === undefined &&
      !repeat.notices.some((notice) => notice.severity === "blocking")) ||
    (draft !== undefined &&
      (!canonicalOrder(draft.runtimeLabels) ||
        // An available input names the exact revision its metadata describes.
        Object.values(draft.inputs).some((input) =>
          input.members !== undefined
            ? input.status !== "available" ||
              repeat.projectId === undefined ||
              input.sourceScope !== "project" ||
              input.metadata !== undefined ||
              input.artifact !== undefined ||
              new Set(
                input.members.map((m) =>
                  JSON.stringify([
                    m.artifact.namespace,
                    m.artifact.name,
                    m.artifact.revision,
                  ]),
                ),
              ).size !== input.members.length
            : input.status === "available" &&
              (input.artifact === undefined ||
                input.metadata === undefined ||
                input.sourceScope === undefined ||
                input.artifact.namespace !==
                  input.metadata.artifact.namespace ||
                input.artifact.name !== input.metadata.artifact.name ||
                input.artifact.revision !== input.metadata.artifact.revision),
        )))
  ) {
    throw invalidRunResponse(result.response.status);
  }
  return repeat;
}

/**
 * The cancellation reason the Server accepts (CancelRunRequest): after
 * trimming, 1 to x-max-utf8-bytes UTF-8 bytes, so text outside ASCII fits
 * fewer characters than its maxLength.
 */
const CANCELLATION_REASON = stringRule(
  "CancelRunRequest",
  "properties",
  "reason",
);

/** The cancellation reason's bound in UTF-8 bytes. */
export const CANCELLATION_REASON_BYTES = schemaLimit(
  "CancelRunRequest",
  "x-max-utf8-bytes",
  "properties",
  "reason",
);

/** Whether a trimmed cancellation reason is one the Server accepts. */
export function validCancellationReason(reason: string): boolean {
  return reason !== "" && CANCELLATION_REASON.test(reason);
}

export async function cancelRun(
  api: PublicAPI,
  runId: string,
  reason: string,
): Promise<CancelRunResponse> {
  requireRunID(runId);
  const normalizedReason = reason.trim();
  if (!validCancellationReason(normalizedReason)) {
    throw new TypeError(
      `Cancellation reason must contain 1–${CANCELLATION_REASON_BYTES} bytes`,
    );
  }
  const result = await api.request((client) =>
    client.POST("/v1/runs/{runId}/cancel", {
      params: { path: { runId } },
      body: { reason: normalizedReason },
    }),
  );
  const response = requireData(result);
  // The Server answers for the Run it was asked to cancel.
  if (response.runId !== runId) {
    throw invalidRunResponse(result.response.status);
  }
  return response;
}

export async function deleteRun(api: PublicAPI, runId: string): Promise<void> {
  requireRunID(runId);
  const result = await api.request((client) =>
    client.DELETE("/v1/runs/{runId}", {
      params: { path: { runId } },
    }),
  );
  if (!result.response.ok) {
    throw publicAPIError(result.response.status, result.error);
  }
}

export async function listRunArtifacts(
  api: PublicAPI,
  request: RunArtifactPageRequest,
): Promise<ArtifactPage> {
  requireRunID(request.runId);
  if (
    request.namespace !== undefined &&
    !ARTIFACT_NAME_PATTERN.test(request.namespace)
  ) {
    throw new TypeError("Run Artifact namespace is invalid");
  }
  const result = await api.request((client) =>
    client.GET("/v1/runs/{runId}/artifacts", {
      params: {
        path: { runId: request.runId },
        query: {
          limit: ARTIFACT_PAGE_SIZE,
          ...(request.namespace === undefined
            ? {}
            : { namespace: request.namespace }),
          ...(request.cursor === undefined ? {} : { cursor: request.cursor }),
        },
      },
    }),
  );
  return requireData(result);
}

export async function getRunArtifactMetadata(
  api: PublicAPI,
  request: RunArtifactDetailRequest,
): Promise<ArtifactMetadata> {
  requireRunID(request.runId);
  requireArtifactIdentity(request.namespace, request.name);
  if (request.revision !== undefined) {
    requireRevision(request.revision);
  }
  const result = await api.request((client) =>
    client.GET("/v1/runs/{runId}/artifacts/{namespace}/{name}/metadata", {
      ...(request.signal === undefined ? {} : { signal: request.signal }),
      params: {
        path: {
          runId: request.runId,
          namespace: request.namespace,
          name: request.name,
        },
        query:
          request.revision === undefined ? {} : { revision: request.revision },
      },
    }),
  );
  return requireRequestedMetadata(
    requireData(result),
    request,
    result.response.status,
  );
}

export async function listRunArtifactVersions(
  api: PublicAPI,
  request: RunArtifactDetailRequest & { cursor?: string },
): Promise<ArtifactPage> {
  requireRunID(request.runId);
  requireArtifactIdentity(request.namespace, request.name);
  const result = await api.request((client) =>
    client.GET("/v1/runs/{runId}/artifacts/{namespace}/{name}/versions", {
      params: {
        path: {
          runId: request.runId,
          namespace: request.namespace,
          name: request.name,
        },
        query: {
          limit: ARTIFACT_PAGE_SIZE,
          ...(request.cursor === undefined ? {} : { cursor: request.cursor }),
        },
      },
    }),
  );
  return requireData(result);
}

export async function getRunArtifactLineage(
  api: PublicAPI,
  request: RunArtifactDetailRequest & { cursor?: string },
): Promise<ArtifactLineagePage> {
  requireRunID(request.runId);
  requireArtifactIdentity(request.namespace, request.name);
  if (request.revision !== undefined) {
    requireRevision(request.revision);
  }
  const result = await api.request((client) =>
    client.GET("/v1/runs/{runId}/artifacts/{namespace}/{name}/lineage", {
      params: {
        path: {
          runId: request.runId,
          namespace: request.namespace,
          name: request.name,
        },
        query: {
          limit: ARTIFACT_PAGE_SIZE,
          ...(request.revision === undefined
            ? {}
            : { revision: request.revision }),
          ...(request.cursor === undefined ? {} : { cursor: request.cursor }),
        },
      },
    }),
  );
  return requireData(result);
}

export async function downloadRunArtifact(
  api: PublicAPI,
  runId: string,
  metadata: ArtifactMetadata,
  signal?: AbortSignal,
): Promise<DownloadedArtifact> {
  const path = `${runArtifactPath(
    runId,
    metadata.artifact.namespace,
    metadata.artifact.name,
  )}${exactRevisionQuery(metadata.artifact.revision)}`;
  return downloadExactArtifact(api, metadata, path, signal);
}

export async function previewRunArtifact(
  api: PublicAPI,
  runId: string,
  metadata: ArtifactMetadata,
  signal?: AbortSignal,
): Promise<string> {
  return previewExactArtifact(metadata, () =>
    downloadRunArtifact(api, runId, metadata, signal),
  );
}

export async function retryRunGateway(
  api: PublicAPI,
  runId: string,
): Promise<void> {
  requireRunID(runId);
  const result = await api.request((client) =>
    client.POST("/v1/runs/{runId}/retry-gateway", {
      params: { path: { runId } },
      body: {},
    }),
  );
  // The Server answers for the Run whose Gateway wait it retries.
  if (requireData(result).runId !== runId)
    throw invalidRunResponse(result.response.status);
}
