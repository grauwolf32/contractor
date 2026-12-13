import { useId, useState } from "react";
import type { EvalCase } from "../../api/evals";
import { Icon } from "../../app/icon";
import { Button, Field, IdChip } from "../../ui";
import { EvalArtifactPicker } from "./artifact-picker";
import { KeyValueEditor, CommaSeparatedInput } from "./common";
export function DatasetCaseEditor({
  value,
  onChange,
  projectId,
}: {
  value: EvalCase;
  onChange: (value: EvalCase) => void;
  projectId: string;
}) {
  const picker = useId();
  const [inputRole, setInputRole] = useState("source");
  const [pick, setPick] = useState(false);
  const [outputRole, setOutputRole] = useState("");
  const [mediaType, setMediaType] = useState("application/json");
  return (
    <div className="eval-case-editor">
      <Field label="Case objective">
        {(control) => (
          <textarea
            {...control}
            value={value.task.objective}
            onChange={(e) =>
              onChange({
                ...value,
                task: { ...value.task, objective: e.target.value },
              })
            }
            required
            placeholder="What should this case evaluate?"
            rows={3}
          />
        )}
      </Field>
      <section>
        <h4 className="eval-subheading">Input materials</h4>
        {Object.keys(value.inputs).length ? (
          <ul className="eval-roles ds-pinned-inputs" role="list">
            {Object.entries(value.inputs).map(([role, ref]) => (
              <li key={role}>
                <Icon name="docs" size={16} />
                <strong title={ref.namespace + "/" + ref.name}>
                  {ref.name}
                </strong>
                <IdChip value={ref.revision} label={`${role} revision`} />
                <small>{role}</small>
                <Button
                  variant="ghost"
                  size="xs"
                  aria-label={`Remove input ${role}`}
                  onClick={() =>
                    onChange({
                      ...value,
                      inputs: Object.fromEntries(
                        Object.entries(value.inputs).filter(
                          ([name]) => name !== role,
                        ),
                      ),
                    })
                  }
                >
                  Remove
                </Button>
              </li>
            ))}
          </ul>
        ) : null}
        <div className="eval-inline-fields">
          <Field label="Input role">
            {(control) => (
              <input
                {...control}
                value={inputRole}
                onChange={(e) => setInputRole(e.target.value)}
              />
            )}
          </Field>
          <Button
            size="sm"
            aria-expanded={pick}
            aria-controls={pick ? picker : undefined}
            disabled={!inputRole.trim()}
            onClick={() => setPick(!pick)}
          >
            Choose material
          </Button>
        </div>
        {pick ? (
          <div id={picker}>
            <EvalArtifactPicker
              role={inputRole.trim()}
              onClose={() => setPick(false)}
              projectId={projectId}
              onSelect={(ref) => {
                onChange({
                  ...value,
                  inputs: { ...value.inputs, [inputRole.trim()]: ref },
                });
                setPick(false);
                setInputRole("");
              }}
            />
          </div>
        ) : null}
      </section>
      <details className="ds-extra">
        <summary>Case settings and expected outputs</summary>
        <div className="eval-case-editor">
          <div className="eval-grid">
            <Field label="Case ID">
              {(control) => (
                <input
                  {...control}
                  value={value.id}
                  onChange={(e) => onChange({ ...value, id: e.target.value })}
                  required
                  maxLength={128}
                />
              )}
            </Field>
            <Field label="Task kind">
              {(control) => (
                <input
                  {...control}
                  value={value.task.kind}
                  onChange={(e) =>
                    onChange({
                      ...value,
                      task: { ...value.task, kind: e.target.value },
                    })
                  }
                  required
                />
              )}
            </Field>
          </div>
          <KeyValueEditor
            label="Task parameters"
            value={value.task.parameters}
            onChange={(parameters) =>
              onChange({ ...value, task: { ...value.task, parameters } })
            }
          />
          <Field
            label="Required capabilities"
            hint="Versioned capabilities, separated by commas (e.g. source.archive@1)."
          >
            {(control) => (
              <CommaSeparatedInput
                {...control}
                value={value.requires}
                onChange={(requires) =>
                  onChange({
                    ...value,
                    requires,
                  })
                }
              />
            )}
          </Field>
          <h4 className="eval-subheading">Expected output roles</h4>
          {Object.keys(value.outputs).length ? (
            <ul className="eval-roles" role="list">
              {Object.entries(value.outputs).map(([role, output]) => (
                <li key={role}>
                  <span className="eval-role-main">
                    <code>{role}</code> · {output.mediaTypes.join(", ")}
                  </span>
                  <label className="eval-checkbox">
                    <input
                      type="checkbox"
                      checked={output.required}
                      onChange={(e) =>
                        onChange({
                          ...value,
                          outputs: {
                            ...value.outputs,
                            [role]: { ...output, required: e.target.checked },
                          },
                        })
                      }
                    />
                    <span>Required output</span>
                  </label>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() =>
                      onChange({
                        ...value,
                        outputs: Object.fromEntries(
                          Object.entries(value.outputs).filter(
                            ([name]) => name !== role,
                          ),
                        ),
                      })
                    }
                  >
                    Remove output {role}
                  </Button>
                </li>
              ))}
            </ul>
          ) : (
            <p className="ui-caption">No output roles yet.</p>
          )}
          <div className="eval-grid">
            <Field label="Output role">
              {(control) => (
                <input
                  {...control}
                  value={outputRole}
                  onChange={(e) => setOutputRole(e.target.value)}
                />
              )}
            </Field>
            <Field label="Output media types">
              {(control) => (
                <input
                  {...control}
                  value={mediaType}
                  onChange={(e) => setMediaType(e.target.value)}
                />
              )}
            </Field>
          </div>
          <div className="ui-toolbar">
            <Button
              size="sm"
              disabled={!outputRole.trim() || !mediaType.trim()}
              onClick={() => {
                onChange({
                  ...value,
                  outputs: {
                    ...value.outputs,
                    [outputRole.trim()]: {
                      mediaTypes: mediaType.split(",").map((x) => x.trim()),
                      required: true,
                    },
                  },
                });
                setOutputRole("");
              }}
            >
              Add output role
            </Button>
          </div>
        </div>
      </details>
    </div>
  );
}
