import { useState } from "react";
import type { Audit } from "../../api/audits";
import { formatShortDateTime } from "../../app/format";
import { auditProfileLabel } from "../../modules/checks/labels";
import { checkPath, sectionPath } from "../../modules/checks/links";
import { useCheckOutcome } from "../../modules/checks/outcome";
import { CheckOutcome } from "../../widgets/check-outcome/view";

export function ProjectOutcome({
  project,
  checks,
}: {
  project: string;
  checks: readonly Audit[];
}) {
  const [selected, setSelected] = useState<string>();
  const audit = checks.find((item) => item.auditId === selected) ?? checks[0];
  if (!audit) return null;
  return (
    <SelectedOutcome
      audit={audit}
      project={project}
      selection={
        <label className="projects-inline-field projects-outcome-choice">
          Recent checks
          <select
            value={audit.auditId}
            onChange={(event) => setSelected(event.currentTarget.value)}
          >
            {checks.map((item, index) => (
              <option value={item.auditId} key={item.auditId}>
                {index === 0 ? "Latest · " : ""}
                {auditProfileLabel(item)} ·{" "}
                {formatShortDateTime(item.createdAt)} · {item.auditId.slice(-6)}
              </option>
            ))}
          </select>
        </label>
      }
    />
  );
}

function SelectedOutcome({
  audit,
  project,
  selection,
}: {
  audit: Audit;
  project: string;
  selection: React.ReactNode;
}) {
  const { outcome } = useCheckOutcome(audit);
  const { auditId, projectId } = audit;
  const work = sectionPath(projectId, auditId, "work");
  return (
    <CheckOutcome
      {...outcome}
      project={project}
      context="project"
      selection={selection}
      links={{
        review: sectionPath(projectId, auditId, "findings"),
        work,
        gaps: work + "?work=gap",
        check: checkPath(projectId, auditId),
        report: `/reports/${encodeURIComponent(auditId)}`,
      }}
    />
  );
}
