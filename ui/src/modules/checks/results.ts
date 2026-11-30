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

/** Both actual owners display the same Server-assembled common result. */
export function readCheckResult(text: string): CheckResultItem[] {
  if (new TextEncoder().encode(text).length > auditSchema["x-maxEncodedBytes"])
    throw new Error("The saved check result exceeds the document size limit");
  const value: unknown = JSON.parse(text);
  if (
    !validate(
      value,
      { $ref: `${auditSchema.$id}#/$defs/result` },
      "2020-12",
      lookup,
      true,
    ).valid
  )
    throw new Error(
      "The saved check result violates its shared document contract",
    );
  return (value as { items: CheckResultItem[] }).items;
}
