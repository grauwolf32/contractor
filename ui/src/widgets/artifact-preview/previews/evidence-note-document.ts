import { conformsTo } from "../../../api/contract";
import type { components } from "../../../api/generated/public";
import { isRecord } from "../../../api/json-guards";

type Schemas = components["schemas"];
type AuditEvidence = {
  interpretation: string;
  tested_conditions: string[];
  limitations: string[];
  sources: Schemas["AuditTaskMaterial"][];
};
export type EvidenceNote =
  | { kind: "proposal"; document: Schemas["FindingProposalDocument"] }
  | { kind: "hypothesis"; document: Schemas["AuditHypothesisDocument"] }
  | { kind: "evidence"; document: AuditEvidence };

function strings(value: unknown): value is string[] {
  return (
    Array.isArray(value) &&
    value.length <= 512 &&
    value.every((line) => typeof line === "string" && line.length > 0)
  );
}

// The reader presents the record's contents. Source links are resolved only
// by the owning receipt, never from untrusted identifiers in artifact bytes.
export function readEvidenceNote(value: unknown): EvidenceNote | undefined {
  if (!isRecord(value)) return;
  if (
    value.schema === "contractor.audit.finding-proposal.v1" &&
    conformsTo("FindingProposalDocument", value)
  )
    return {
      kind: "proposal",
      document: value as Schemas["FindingProposalDocument"],
    };
  if (
    value.schema === "contractor.audit.hypothesis.v1" &&
    conformsTo("AuditHypothesisDocument", value)
  )
    return {
      kind: "hypothesis",
      document: value as Schemas["AuditHypothesisDocument"],
    };
  if (
    value.schema === "contractor.audit.evidence.v1" &&
    typeof value.interpretation === "string" &&
    value.interpretation.trim().length > 0 &&
    value.interpretation.length <= 65536 &&
    strings(value.tested_conditions) &&
    strings(value.limitations) &&
    Array.isArray(value.sources) &&
    value.sources.length > 0 &&
    value.sources.length <= 256 &&
    value.sources.every((v) => conformsTo("AuditTaskMaterial", v))
  )
    return {
      kind: "evidence",
      document: {
        interpretation: value.interpretation,
        tested_conditions: value.tested_conditions,
        limitations: value.limitations,
        sources: value.sources,
      },
    };
  return undefined;
}
