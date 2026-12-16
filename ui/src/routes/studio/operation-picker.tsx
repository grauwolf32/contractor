import { useId, useRef, useState } from "react";
import { Dialog, DialogHeader } from "../../app/dialog";
import { Button, Field } from "../../ui";
import { DraftField } from "./advanced-fields";
import { at, record, textValue, type Path } from "./document";
import { useDraftEdit, type FormEditor } from "./form-editor";
import { setArgumentSource } from "./advanced-edits";
import {
  operationFor,
  namedFiles,
  bindingLabel,
  operations,
  type Operation,
  type Slot,
} from "../../api/operation-catalog";
import { QuestionEditor, FormatSource } from "./question-editor";
import { argumentFor, operationIssues } from "./operations";

function names(slots: Slot[]) {
  return (
    slots
      .map((slot) =>
        slot.name === "*"
          ? namedFiles(slots)
          : slot.name +
            (slot.required ? "" : " (optional)") +
            (slot.types ? " · " + slot.types.join(", ") : ""),
      )
      .join(", ") || "None"
  );
}
function Details({
  op,
  conditional = false,
}: {
  op: Operation;
  conditional?: boolean;
}) {
  return (
    <section className="studio-operation">
      <strong>{op.ref}</strong>
      <p>{op.purpose}</p>
      <dl>
        <dt>Inputs</dt>
        <dd>{op.inputs.map(names).join(" or ")}</dd>
        <dt>
          Arguments
          {op.arguments.length ? " · " + bindingLabel(op) : ""}
        </dt>
        <dd>{names(op.arguments)}</dd>
        <dt>Results</dt>
        <dd>
          {names(
            conditional
              ? op.outputs.map((slot) => ({ ...slot, required: false }))
              : op.outputs,
          )}
        </dd>
        <dt>{op.project ? "Project required" : "No Project required"}</dt>
        <dd>
          {op.write ? (
            <strong>Direct write. {op.write}</strong>
          ) : (
            "No direct write. Workflow output publication is separate."
          )}
        </dd>
      </dl>
    </section>
  );
}

type PickerProps = {
  current?: string;
  disabled?: boolean;
  choose: (op: Operation, alternative: number) => void;
};
export function OperationPicker(props: PickerProps) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button disabled={props.disabled} onClick={() => setOpen(true)}>
        {props.current === undefined
          ? "+ Server operation"
          : "Change operation"}
      </Button>
      {open && <Chooser {...props} close={() => setOpen(false)} />}
    </>
  );
}

function Chooser({
  current,
  choose,
  close,
}: PickerProps & { close: () => void }) {
  const id = useId(),
    search = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState(""),
    [selected, setSelected] = useState(current),
    [alternative, setAlternative] = useState(0);
  const filtered = operations.filter((op) =>
    [op.title, op.group, op.ref, op.purpose]
      .join(" ")
      .toLowerCase()
      .includes(query.trim().toLowerCase()),
  );
  const groups = new Map<string, Operation[]>();
  for (const row of filtered) {
    const group = groups.get(row.group);
    if (group) group.push(row);
    else groups.set(row.group, [row]);
  }
  const op = filtered.find((row) => row.ref === selected) ?? filtered[0];
  return (
    <Dialog
      className="ui-dialog ui-panel studio-catalog-dialog"
      labelledBy={id}
      initialFocusRef={search}
      onRequestClose={close}
    >
      <DialogHeader
        id={id}
        title="Choose a Server operation"
        eyebrow="Local catalog"
        close={{ label: "Close operations", onClose: close }}
      />
      <Field label="Find an operation" className="studio-field">
        {(control) => (
          <input
            {...control}
            ref={search}
            type="search"
            maxLength={200}
            placeholder="Name, group or purpose"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setAlternative(0);
            }}
          />
        )}
      </Field>
      {op ? (
        <>
          <Field label="Operation" className="studio-field">
            {(control) => (
              <select
                {...control}
                value={op.ref}
                onChange={(event) => {
                  setSelected(event.target.value);
                  setAlternative(0);
                }}
              >
                {Array.from(groups).map(([group, items]) => (
                  <optgroup key={group} label={group}>
                    {items.map((row) => (
                      <option key={row.ref} value={row.ref}>
                        {row.title} · {row.ref}
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
            )}
          </Field>
          <Details op={op} />
          {current !== undefined ? (
            <p>
              Only the reference changes. Review existing bindings and
              transitions before publishing.
            </p>
          ) : op.inputs.length > 1 ? (
            <Field label="Input group" className="studio-field">
              {(control) => (
                <select
                  {...control}
                  value={alternative}
                  onChange={(event) =>
                    setAlternative(Number(event.target.value))
                  }
                >
                  {op.inputs.map((slots, index) => (
                    <option key={index} value={index}>
                      {names(slots)}
                    </option>
                  ))}
                </select>
              )}
            </Field>
          ) : null}
        </>
      ) : (
        <p role="status">No operations match this search.</p>
      )}
      <div className="ui-dialog-actions">
        <Button onClick={close}>Cancel</Button>
        <Button
          variant="primary"
          disabled={!op || op.ref === current}
          onClick={() => {
            if (op) {
              choose(op, alternative);
              close();
            }
          }}
        >
          {current === undefined ? "Add operation" : "Use operation"}
        </Button>
      </div>
    </Dialog>
  );
}

export function OperationInspector({
  editor,
  path,
}: {
  editor: FormEditor;
  path: Path;
}) {
  const stage = record(at(editor.draft.value, path)),
    selection = record(stage.operation),
    ref = textValue(selection.ref),
    op = operationFor(ref);
  const args = record(selection.arguments);
  const issues = operationIssues(stage);
  const { edit, error } = useDraftEdit(editor.draft, editor.onReplace);
  return (
    <>
      <h3>Server operation</h3>
      {op ? (
        <Details
          op={op}
          conditional={
            ref === "openapi-diff@1" && Object.hasOwn(args, "format_from")
          }
        />
      ) : (
        <p>{ref}</p>
      )}
      <OperationPicker
        current={ref}
        choose={(next) =>
          editor.onPatch([...path, "operation", "ref"], next.ref)
        }
      />
      {issues.length > 0 && (
        <div role="alert">
          {issues.map((issue) => (
            <p key={issue}>{issue}</p>
          ))}
          <p>
            Edit the bindings below or use block YAML. Your existing settings
            are preserved.
          </p>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      {ref === "human-input@1" &&
      op?.arguments.every(
        ({ name }) => record(args[name]).source === "literal",
      ) ? (
        <QuestionEditor direct editor={editor} path={path} />
      ) : ref === "openapi-diff@1" ? (
        <FormatSource editor={editor} path={path} />
      ) : (
        op?.arguments.map(({ name }) => {
          const p = [...path, "operation", "arguments", name];
          if (!Object.hasOwn(args, name))
            return (
              <Button
                key={name}
                onClick={() => editor.onPatch(p, argumentFor(op, name))}
              >
                Add argument {name}
              </Button>
            );
          const parameter = record(args[name]).source === "parameter";
          return (
            <div key={name} className="studio-group">
              {op.binding === "string" && (
                <Field label={name + " source"} className="studio-field">
                  {(control) => (
                    <select
                      {...control}
                      value={textValue(record(args[name]).source)}
                      onChange={(event) =>
                        edit((doc) =>
                          setArgumentSource(doc, p, event.target.value),
                        )
                      }
                    >
                      <option value="parameter">Parameter</option>
                      <option value="literal">Literal</option>
                    </select>
                  )}
                </Field>
              )}
              <DraftField
                editor={editor}
                path={[...p, parameter ? "name" : "value"]}
                label={name + (parameter ? " parameter" : " literal")}
              />
              <Button onClick={() => editor.onRemove(p, "argument " + name)}>
                Remove argument {name}
              </Button>
            </div>
          );
        })
      )}
    </>
  );
}
