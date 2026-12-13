import { dereference, validate, type Schema } from "@cfworker/json-schema";
import auditSchema from "../../../../api/audit/v1/contract.schema.json";
import materialSchema from "../../../../api/v1alpha1/material-set.schema.json";
import commonSchema from "../../../../api/v1alpha1/common.schema.json";
import type { components } from "../../api/generated/public";

const lookup = dereference(commonSchema as Schema);
dereference(materialSchema as Schema, lookup);
dereference(auditSchema as Schema, lookup);

export interface CheckResultItem {
  item_key: string;
  author: "model";
  verdict?: "supported" | "refuted" | "inconclusive";
  rationale: string;
  tested_conditions: string[];
  limitations: string[];
  evidence: components["schemas"]["AuditTaskMaterial"][];
  origin: {
    audit_id?: string;
    task_id?: string;
    run_id: string;
    finding?: components["schemas"]["FindingCheck"];
    hypothesis?: { id: string; revision: number };
  };
}

type ProposedHypothesis = {
  statement: string;
  scope: Record<string, string>;
  grounds: string;
  sources?: string[];
};
export interface AuditProposals {
  hypotheses: Record<string, ProposedHypothesis>;
  work: {
    key: string;
    workflow: string;
    objective: string;
    hypothesis?: string;
    inputs?: Record<string, string>;
  }[];
  selected_materials?: Record<
    string,
    components["schemas"]["ExactArtifactRef"]
  >;
}
export type AuthoredConclusion = Omit<CheckResultItem, "author" | "origin">;
type AuditDocuments = {
  result: { items: CheckResultItem[] };
  proposals: AuditProposals;
  conclusions: { items: AuthoredConclusion[] };
};

export function readAuditDocument<K extends keyof AuditDocuments>(
  source: string,
  kind: K,
  parsed?: unknown,
): AuditDocuments[K] {
  if (
    new TextEncoder().encode(source).length > auditSchema["x-maxEncodedBytes"]
  )
    throw new Error("The saved check result exceeds the document size limit");
  const value: unknown = parsed === undefined ? JSON.parse(source) : parsed;
  if (
    !validate(
      value,
      { $ref: `${auditSchema.$id}#/$defs/${kind}` },
      "2020-12",
      lookup,
      true,
    ).valid
  )
    throw new Error(
      "The saved check result violates its shared document contract",
    );
  return value as AuditDocuments[K];
}

export function readCheckResult(text: string): CheckResultItem[] {
  return readAuditDocument(text, "result").items;
}
