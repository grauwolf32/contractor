import type { components } from "./generated/public";
import type { PublicAPI } from "./client";
import { requireData, invalidAPIResponse } from "./error";

export type DuplicateGroup =
  components["schemas"]["FindingDuplicateReviewGroup"];
type DuplicateSelection = components["schemas"]["DuplicateFindingSelection"];
export type ConfirmDuplicates =
  components["schemas"]["ConfirmFindingDuplicatesRequest"];
export const MAX_DUPLICATE_SELECTION = 64;

export async function reviewFindingDuplicates(
  api: PublicAPI,
  projectId: string,
  findings: DuplicateSelection[],
) {
  const result = await api.request((client) =>
    client.POST("/v1/projects/{projectId}/findings/duplicate-review", {
      params: { path: { projectId } },
      body: { findings },
    }),
  );
  const value = requireData(result);
  const selected = new Map(
    findings.map((item) => [item.findingId, item.revision]),
  );
  const seen = new Set<string>();
  for (const group of value.groups) {
    const ids = new Set(group.members.map((item) => item.findingId));
    for (const item of group.members) {
      if (
        seen.has(item.findingId) ||
        selected.get(item.findingId) !== item.revision
      )
        throw invalidAPIResponse(
          result.response.status,
          "Duplicate review does not match the selected findings",
        );
      seen.add(item.findingId);
    }
    if (
      group.pairs.some(
        (pair) => !ids.has(pair.leftId) || !ids.has(pair.rightId),
      )
    )
      throw invalidAPIResponse(
        result.response.status,
        "Duplicate review explanation references another group",
      );
  }
  if (value.selectedCount !== findings.length)
    throw invalidAPIResponse(
      result.response.status,
      "Duplicate review selection count differs",
    );
  return value;
}

export async function confirmFindingDuplicates(
  api: PublicAPI,
  projectId: string,
  body: ConfirmDuplicates,
  idempotencyKey: string,
) {
  const result = await api.request((client) =>
    client.POST("/v1/projects/{projectId}/findings/duplicates", {
      params: {
        path: { projectId },
        header: { "Idempotency-Key": idempotencyKey },
      },
      body,
    }),
  );
  const value = requireData(result);
  const expected = new Map(
    body.members.map((item) => [item.findingId, item.revision + 1]),
  );
  if (
    value.target.findingId !== body.target.findingId ||
    value.target.revision !== body.target.revision ||
    value.members.length !== expected.size ||
    new Set(value.members.map((item) => item.findingId)).size !==
      expected.size ||
    value.members.some((item) => expected.get(item.findingId) !== item.revision)
  )
    throw invalidAPIResponse(
      result.response.status,
      "Duplicate decision does not match the selected findings",
    );
  return value;
}
