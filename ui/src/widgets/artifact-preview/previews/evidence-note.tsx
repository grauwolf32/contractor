import { plural } from "../../../app/format";
import type { components } from "../../../api/generated/public";
import { severityLabel } from "../../../app/vocabulary";
import { ResultConditions } from "../../check-result/assessment";
import { ResultFields } from "./result-fields";
import type { EvidenceNote } from "./evidence-note-document";

type Fields = Record<string, unknown> | unknown[];
function More({ title, fields }: { title: string; fields: Fields }) {
  if (!Object.keys(fields).length) return null;
  return (
    <details>
      <summary>{title}</summary>
      <ResultFields value={fields} />
    </details>
  );
}
export default function EvidenceNotePreview({ note }: { note: EvidenceNote }) {
  if (note.kind === "evidence") {
    const { document } = note;
    return (
      <section
        className="result-preview saved-output"
        aria-label="Audit evidence"
      >
        <header>
          <h3>Audit evidence</h3>
          <span className="ui-caption">
            {plural(document.sources.length, "retained source")}
          </span>
        </header>
        <p>{document.interpretation}</p>
        <ResultConditions
          conditions={document.tested_conditions}
          limitations={document.limitations}
        />
        <More title="Retained sources" fields={document.sources} />
      </section>
    );
  }
  if (note.kind === "hypothesis") {
    const d = note.document;
    return (
      <section
        className="result-preview saved-output"
        aria-label="Audit hypothesis"
      >
        <header>
          <h3>Audit hypothesis</h3>
        </header>
        <strong>{d.statement}</strong>
        <p>{d.grounds}</p>
        <More title="Scope" fields={d.scope} />
        <More title="Sources" fields={d.sources ?? []} />
      </section>
    );
  }
  const d: components["schemas"]["FindingProposalDocument"] = note.document;
  return (
    <section
      className="result-preview saved-output"
      aria-label="Finding proposal"
    >
      <header>
        <h3>{d.title}</h3>
        <span className="ui-caption">
          Finding proposal
          {d.severity_suggestion &&
            " · Suggested severity " + severityLabel(d.severity_suggestion)}
        </span>
      </header>
      <p>{d.description}</p>
      {d.subject && (
        <p className="ui-caption">
          {d.subject.kind} · <code>{d.subject.key}</code>
        </p>
      )}
      {d.hypothesis && <p>{d.hypothesis}</p>}
      <More title="Preconditions" fields={d.preconditions} />
      <More title="Limitations" fields={d.limitations} />
      <More title="Evidence references" fields={d.evidence_ids} />
      <More title="Proposed checks" fields={d.proposed_checks} />
      <More title="Locations" fields={d.locations ?? []} />
      <More title="Standards" fields={d.standard_refs} />
    </section>
  );
}
