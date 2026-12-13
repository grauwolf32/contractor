import { useState, type ReactNode } from "react";
import { plural } from "../../../app/format";
import type {
  AuditProposals,
  AuthoredConclusion,
} from "../../../modules/checks/results";
import { ResultConditions, ResultVerdict } from "../../check-result/assessment";
import { ResultFields } from "./result-fields";

function OutputItem({
  title,
  badge,
  initialOpen = false,
  children,
}: {
  title: string;
  badge?: ReactNode;
  initialOpen?: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(initialOpen);
  return (
    <details
      className="result-preview-item"
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>
        <span>{title}</span>
        {badge}
      </summary>
      {open && <div className="result-preview-body">{children}</div>}
    </details>
  );
}

export default function AuditOutput(
  props: { proposals: AuditProposals } | { items: AuthoredConclusion[] },
) {
  if ("items" in props)
    return (
      <section
        className="result-preview saved-output"
        aria-label="Model conclusions"
      >
        <header>
          <h3>Model conclusions</h3>
          <p className="ui-caption">{plural(props.items.length, "item")}</p>
        </header>
        {props.items.map((item, index) => (
          <OutputItem
            title={item.item_key}
            badge={<ResultVerdict item={item} />}
            initialOpen={index === 0}
            key={index}
          >
            <p>{item.rationale}</p>
            <ResultConditions
              conditions={item.tested_conditions}
              limitations={item.limitations}
            />
            {item.evidence.length > 0 && (
              <details>
                <summary>
                  {plural(item.evidence.length, "evidence reference")}
                </summary>
                <ResultFields value={item.evidence} />
              </details>
            )}
          </OutputItem>
        ))}
      </section>
    );
  const { hypotheses, work, selected_materials } = props.proposals;
  return (
    <section
      className="result-preview saved-output"
      aria-label="Audit proposals"
    >
      <header>
        <h3>Audit proposals</h3>
        <p className="ui-caption">
          {plural(Object.keys(hypotheses).length, "hypothesis", "hypotheses")} ·{" "}
          {plural(work.length, "proposed task")}
        </p>
      </header>
      {Object.entries(hypotheses).map(([id, h], index) => (
        <OutputItem title={h.statement} initialOpen={index === 0} key={id}>
          <strong>Grounds</strong>
          <p>{h.grounds}</p>
          {Object.keys(h.scope).length > 0 && (
            <>
              <strong>Scope</strong>
              <ResultFields value={h.scope} />
            </>
          )}
          {h.sources?.length ? (
            <p className="ui-caption">Sources · {h.sources.join(", ")}</p>
          ) : null}
          <code className="ui-caption">{id}</code>
        </OutputItem>
      ))}
      {work.length > 0 && (
        <>
          <h4>Proposed work</h4>
          {work.map((task, index) => (
            <OutputItem key={index} title={task.objective}>
              <ResultFields value={task} />
            </OutputItem>
          ))}
        </>
      )}
      {selected_materials && Object.keys(selected_materials).length > 0 && (
        <details>
          <summary>Selected materials</summary>
          <ResultFields value={selected_materials} />
        </details>
      )}
    </section>
  );
}
