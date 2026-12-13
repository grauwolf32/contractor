import type { QueryClient } from "@tanstack/react-query";
import type { PublicAPI } from "../../api/client";
import type { ExactArtifactRef } from "../../api/artifacts";
import { artifactScopeKeys } from "../../api/query-keys";
import {
  getProjectArtifactMetadata,
  downloadProjectArtifact,
} from "../../api/project-artifacts";
import { isRecord } from "../../api/json-guards";
import { schemaViolation } from "../../api/contract";
import { readCheckResult } from "../../modules/checks/results";
import auditSchema from "../../../../api/audit/v1/contract.schema.json";
import type { components } from "../../api/generated/public";

export function checkHistoryKey(project: string, receipt: string) {
  return ["project-findings", project, "sources", receipt, "history"];
}

export function projectDocumentKey(project: string, ref: ExactArtifactRef) {
  return [
    ...artifactScopeKeys({ kind: "project", id: project }).metadata(
      ref.namespace,
      ref.name,
      ref.revision,
    ),
    "document",
  ];
}

export async function readProjectDocument(
  api: PublicAPI,
  cache: QueryClient,
  projectId: string,
  ref: ExactArtifactRef,
  signal: AbortSignal,
): Promise<unknown> {
  const metadata = await cache.fetchQuery({
    queryKey: artifactScopeKeys({ kind: "project", id: projectId }).metadata(
      ref.namespace,
      ref.name,
      ref.revision,
    ),
    queryFn: () =>
      getProjectArtifactMetadata(api, { projectId, ...ref, signal }),
    staleTime: Infinity,
  });
  if (ref.namespace === "finding-history" && !metadata.frozen)
    throw new Error("The source history record is not frozen");
  if (
    metadata.mediaType !== "application/json" ||
    metadata.size > auditSchema["x-maxEncodedBytes"]
  )
    throw new Error(
      "This record exceeds the check document limit or is not JSON. Open the exact material to inspect it.",
    );
  const value = await downloadProjectArtifact(api, projectId, metadata, signal);
  return JSON.parse(await value.blob.text()) as unknown;
}

export function exactRef(value: unknown): ExactArtifactRef {
  if (schemaViolation("ExactArtifactRef", value) !== undefined)
    throw new Error("The saved record has an invalid exact material reference");
  return value as ExactArtifactRef;
}

/** Read one acknowledged Finding result; a model statement alone is insufficient. */
export async function readFindingResult(
  api: PublicAPI,
  cache: QueryClient,
  projectId: string,
  findingId: string,
  receiptId: string,
  ref: ExactArtifactRef,
  signal: AbortSignal,
) {
  if (ref.namespace !== "finding-history")
    throw new Error("Select a retained source history acknowledgement");
  const ack = await cache.fetchQuery({
    queryKey: projectDocumentKey(projectId, ref),
    queryFn: () => readProjectDocument(api, cache, projectId, ref, signal),
    staleTime: Infinity,
  });
  if (
    !isRecord(ack) ||
    ack.schema !== "contractor.finding.source-history.v1" ||
    ack.kind !== "judgment" ||
    ack.receiptId !== receiptId ||
    typeof ack.runId !== "string" ||
    !isRecord(ack.link) ||
    ack.link.scope !== "project" ||
    !isRecord(ack.link.artifact) ||
    schemaViolation("FindingExactArtifact", ack.link.artifact) !== undefined
  )
    throw new Error(
      "Select an accepted check result from this source's history",
    );
  const resultRef = exactRef(ack.link.artifact.ref);
  const doc = await cache.fetchQuery({
    queryKey: projectDocumentKey(projectId, resultRef),
    queryFn: () =>
      readProjectDocument(api, cache, projectId, resultRef, signal),
    staleTime: Infinity,
  });
  const items = readCheckResult(JSON.stringify(doc));
  const item = items[0];
  if (
    items.length !== 1 ||
    !item?.verdict ||
    item.origin.run_id !== ack.runId ||
    item.origin.finding?.findingId !== findingId ||
    item.origin.finding.receiptId !== receiptId
  )
    throw new Error(
      "The accepted result does not belong to this Finding and source",
    );
  return { item, ref, resultRef, runId: ack.runId };
}

type Material = components["schemas"]["AuditTaskMaterial"];

export function checkMaterials(value: unknown, projectId: string): Material[] {
  if (
    !Array.isArray(value) ||
    value.length > auditSchema.$defs.result_item.properties.evidence.maxItems ||
    value.some(
      (item) =>
        schemaViolation("AuditTaskMaterial", item) !== undefined ||
        item.scope_kind !== "project" ||
        item.scope_id !== projectId,
    )
  )
    throw new Error(
      "Check evidence does not belong to this Project or violates its material contract",
    );
  return value as Material[];
}

export function checkEvidence(
  value: unknown,
  projectId: string,
  findingId: string,
  receiptId: string,
  runId: string,
) {
  if (
    !isRecord(value) ||
    value.schema !== "contractor.audit.evidence.v1" ||
    !isRecord(value.origin) ||
    value.origin.run_id !== runId ||
    !isRecord(value.origin.finding) ||
    schemaViolation("FindingCheck", value.origin.finding) !== undefined ||
    value.origin.finding.findingId !== findingId ||
    value.origin.finding.receiptId !== receiptId ||
    typeof value.interpretation !== "string"
  )
    throw new Error("The evidence record does not belong to this check");
  const strings = (items: unknown) => {
    if (
      !Array.isArray(items) ||
      !items.every((v): v is string => typeof v === "string")
    )
      throw new Error("Invalid saved check conditions");
    return items;
  };
  return {
    sources: checkMaterials(value.sources, projectId),
    interpretation: value.interpretation,
    conditions: strings(value.tested_conditions),
    limitations: strings(value.limitations),
  };
}
