import { useState } from "react";
import type { CheckResultItem } from "../../../modules/checks/results";
import { plural } from "../../../app/format";
import { ResultConditions, ResultVerdict } from "../../check-result/assessment";

function RecordedItem({
  item,
  single,
}: {
  item: CheckResultItem;
  single: boolean;
}) {
  const [open, setOpen] = useState(single);
  const finding = item.origin.finding;
  return (
    <details
      className="result-preview-item"
      open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>
        <span>
          {finding
            ? (finding.source ? "Source analysis" : "HTTP observation") +
              (finding.baseline ? " · Retest" : " · Validation")
            : item.item_key}
          {finding && !single && <> · {item.item_key}</>}
        </span>
        <ResultVerdict item={item} />
      </summary>
      {open && (
        <div className="result-preview-body">
          {finding && <strong>{finding.assertion}</strong>}
          <p>{item.rationale}</p>
          {finding?.source && (
            <p className="ui-caption">
              Inspected archive ·{" "}
              <code>
                {finding.source.namespace}/{finding.source.name}@
                {finding.source.revision}
              </code>
            </p>
          )}
          {finding?.baseline && (
            <details>
              <summary>Baseline record</summary>
              <code>
                {finding.baseline.namespace}/{finding.baseline.name}@
                {finding.baseline.revision}
              </code>
            </details>
          )}
          <ResultConditions
            conditions={item.tested_conditions}
            limitations={item.limitations}
          />
          {item.evidence.length > 0 && (
            <details>
              <summary>
                {plural(item.evidence.length, "evidence reference")}
              </summary>
              <ul>
                {item.evidence.map((m, i) => (
                  <li key={i}>
                    <code>
                      {m.ref.namespace}/{m.ref.name}@{m.ref.revision}
                    </code>{" "}
                    · {m.scope_kind} · {m.scope_id}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </details>
  );
}

export default function CheckResultPreview({
  items,
}: {
  items: CheckResultItem[];
}) {
  return (
    <section className="result-preview" aria-label="Recorded check result">
      <h3>Recorded check result</h3>
      <p className="ui-caption">
        Model assessment · {plural(items.length, "item")}
      </p>
      {items.map((item, i) => (
        <RecordedItem key={i} item={item} single={items.length === 1} />
      ))}
    </section>
  );
}
