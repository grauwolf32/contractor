import { useRef } from "react";
import type { EvalDatasetInput } from "../../api/evals";
import { Button, Field } from "../../ui";
import { KeyValueEditor } from "./common";

type Rubric = EvalDatasetInput["privateChecks"][number];
export type DraftRubric = { key: number; value: Rubric };
export function DatasetRubrics({
  checks,
  onChange,
}: {
  checks: DraftRubric[];
  onChange: (v: DraftRubric[]) => void;
}) {
  const serial = useRef(0);
  function update(index: number, patch: Partial<Rubric>) {
    onChange(
      checks.map((c, i) =>
        i === index ? { ...c, value: { ...c.value, ...patch } } : c,
      ),
    );
  }
  return (
    <details className="ds-extra">
      <summary>Private human review rubrics</summary>
      <div className="eval-case-editor">
        <p className="ui-caption">
          Only the evaluator and owner review screen can read these rubrics.
        </p>
        {checks.map(({ value: r, key }, i) => (
          <fieldset key={key} className="eval-subfieldset">
            <legend>Rubric {i + 1}</legend>
            <div className="eval-grid">
              <Field label="Review criterion ID">
                {(control) => (
                  <input
                    {...control}
                    value={r.id}
                    onChange={(e) => update(i, { id: e.target.value })}
                  />
                )}
              </Field>
              <Field label="Rubric revision">
                {(control) => (
                  <input
                    {...control}
                    value={r.revision}
                    onChange={(e) => update(i, { revision: e.target.value })}
                  />
                )}
              </Field>
            </div>
            <Field label="Private rubric">
              {(control) => (
                <textarea
                  {...control}
                  rows={4}
                  value={r.rubric}
                  onChange={(e) => update(i, { rubric: e.target.value })}
                />
              )}
            </Field>
            <KeyValueEditor
              label="Private expectations"
              value={r.expected}
              onChange={(expected) => update(i, { expected })}
            />
            <Button
              size="sm"
              variant="ghost"
              onClick={() => onChange(checks.filter((_, n) => n !== i))}
            >
              Remove rubric
            </Button>
          </fieldset>
        ))}
        <div>
          <Button
            size="sm"
            onClick={() =>
              onChange([
                ...checks,
                {
                  key: ++serial.current,
                  value: { id: "", revision: "r1", rubric: "", expected: {} },
                },
              ])
            }
          >
            Add human rubric
          </Button>
        </div>
      </div>
    </details>
  );
}
