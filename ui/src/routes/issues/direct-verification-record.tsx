import { Link } from "react-router";
import { conformsTo } from "../../api/contract";
import type { components } from "../../api/generated/public";
import { isRecord } from "../../api/json-guards";
import { artifactDetailPath } from "../../app/artifact-path";
import { readableValue } from "../../app/vocabulary";
import { checkPath } from "../../modules/checks/links";
import { StatusChip } from "../../ui";

type ExactMaterial = components["schemas"]["FindingExactArtifact"];
function isMaterial(value: unknown): value is ExactMaterial {
  return conformsTo("FindingExactArtifact", value);
}

/** A historical source assessment retained by an Audit, independent of current triage. */
export function DirectVerificationRecord({
  value,
  projectId,
}: {
  value: Record<string, unknown>;
  projectId: string;
}) {
  const { original, materials } = value;
  if (
    !isRecord(original) ||
    typeof original.auditId !== "string" ||
    !conformsTo("ResourceId", original.auditId) ||
    !conformsTo("ResourceId", original.recordId) ||
    !isRecord(materials) ||
    !isMaterial(materials.result) ||
    !isMaterial(materials.contract)
  )
    return (
      <p role="alert">The saved direct verification record is incomplete.</p>
    );
  const assessment = original.semanticAssessment;
  if (
    assessment !== "supported" &&
    assessment !== "refuted" &&
    assessment !== "inconclusive" &&
    assessment !== "blocked"
  )
    return (
      <p role="alert">This direct verification assessment is unsupported.</p>
    );
  const scope = { kind: "project", id: projectId } as const;
  return (
    <section
      className="issues-direct-verification"
      aria-label="Direct verification"
    >
      <header className="issues-source-heading">
        <h5>Direct verification</h5>
        <StatusChip
          size="sm"
          tone={assessment === "blocked" ? "blocked" : "info"}
        >
          {readableValue(assessment)}
        </StatusChip>
      </header>
      <p className="ui-caption">
        Assessment recorded by the originating check for this source.
      </p>
      <ul>
        <li>
          <Link to={artifactDetailPath(scope, materials.result.ref)}>
            Verification result
          </Link>
        </li>
        <li>
          <Link to={artifactDetailPath(scope, materials.contract.ref)}>
            Verification contract
          </Link>
        </li>
        <li>
          <Link to={checkPath(projectId, original.auditId)}>
            Originating check
          </Link>
        </li>
      </ul>
    </section>
  );
}
