import { StatusChip } from "../../../ui";
import { severityLabel } from "../../../app/vocabulary";
import type { RetainedEvidence } from "./retained-evidence-document";

const severityTone = {
  critical: "blocked",
  high: "blocked",
  medium: "warning",
  low: "info",
} as const;

export default function RetainedEvidencePreview({
  document,
}: {
  document: RetainedEvidence;
}) {
  return (
    <section
      className="result-preview retained-evidence"
      aria-label={document.title}
    >
      <header>
        <h3>{document.title}</h3>
        <p className="ui-caption">{document.summary}</p>
      </header>
      {document.note && <p className="ui-caption">{document.note}</p>}
      {document.rows.map((row, index) => (
        <details
          className="result-preview-item"
          key={row.key}
          open={index === 0}
        >
          <summary>
            <span>{row.title}</span>
            {row.severity && (
              <StatusChip
                size="sm"
                glyph={false}
                tone={severityTone[row.severity]}
              >
                {severityLabel(row.severity)}
              </StatusChip>
            )}
            {row.location && (
              <code className="retained-evidence-location">{row.location}</code>
            )}
          </summary>
          <div className="result-preview-body">
            {row.context && <p className="ui-caption">{row.context}</p>}
            {row.text && <p>{row.text}</p>}
            {row.literal !== undefined && (
              <pre className="artifact-preview">{row.literal}</pre>
            )}
            {!row.context && !row.text && row.literal === undefined && (
              <code>{row.key}</code>
            )}
          </div>
        </details>
      ))}
    </section>
  );
}
