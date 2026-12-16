import { Button, Field } from "../../ui";
import { DraftField } from "./advanced-fields";
import { at, record, textValue, type Path } from "./document";
import { useDraftEdit, type FormEditor } from "./form-editor";
import { formats, questionConsumer, questionDefaults } from "./questions";
import { resultFor } from "./operations";
import { operationFor } from "../../api/operation-catalog";

type Props = { editor: FormEditor; path: Path };

export function QuestionEditor({
  editor,
  path,
  direct = false,
}: Props & { direct?: boolean }) {
  const key = direct
    ? [...path, "operation", "arguments"]
    : [...path, "askHuman"];
  const config = at(editor.draft.value, key);
  if (!direct && config === undefined)
    return (
      <Button onClick={() => editor.onPatch(key, questionDefaults)}>
        Add owner question
      </Button>
    );
  const form = record(config);
  const field = (name: string) =>
    direct ? [...key, name, "value"] : [...key, name];
  const options = direct
    ? textValue(record(form.options).value).split(",").filter(Boolean)
    : Array.isArray(form.options)
      ? form.options
      : [];
  const toggle = (choice: string) => {
    const updated = options.includes(choice)
      ? options.filter((value) => value !== choice)
      : [...options, choice];
    editor.onPatch(field("options"), updated.join(","));
  };
  return (
    <div className="studio-group">
      <strong>Owner question</strong>
      {!direct && (
        <p className="ui-caption">
          Describe the decision. The author can ask in its own words and must
          use these choices.
        </p>
      )}
      <DraftField
        editor={editor}
        path={field("question")}
        label={direct ? "Question" : "Decision to clarify"}
        multiline
      />
      {direct ? (
        <>
          <p className="ui-caption">Offer at least two report formats.</p>
          {Array.from(new Set([...formats, ...options])).map((choice) => (
            <label key={choice} className="studio-question-choice">
              <input
                type="checkbox"
                checked={options.includes(choice)}
                onChange={() => toggle(choice)}
              />
              {choice === "markdown"
                ? "Markdown"
                : choice === "json"
                  ? "JSON"
                  : choice === "both"
                    ? "Both"
                    : choice}
            </label>
          ))}
        </>
      ) : (
        <>
          {options.map((_, i) => (
            <div className="studio-question-option" key={i}>
              <DraftField
                editor={editor}
                path={[...key, "options", i]}
                label={`Choice ${i + 1}`}
              />
              <Button
                size="sm"
                disabled={options.length <= 2}
                onClick={() =>
                  editor.onRemove([...key, "options", i], `choice ${i + 1}`)
                }
              >
                Remove
              </Button>
            </div>
          ))}
          <Button
            disabled={options.length >= 8}
            onClick={() =>
              editor.onPatch([...key, "options"], [...options, ""])
            }
          >
            Add choice
          </Button>
          <Field label="Maximum questions" className="studio-field">
            {(control) => (
              <select
                {...control}
                value={textValue(form.maxQuestions ?? 1)}
                onChange={(event) =>
                  editor.onPatch(
                    [...key, "maxQuestions"],
                    Number(event.target.value),
                  )
                }
              >
                <option value="1">One</option>
                <option value="2">Two · no context compaction</option>
              </select>
            )}
          </Field>
        </>
      )}
      <DraftField
        editor={editor}
        path={field(direct ? "timeout_seconds" : "timeoutSeconds")}
        label="Reply time (seconds)"
        number={!direct}
      />
      {!direct && (
        <Button onClick={() => editor.onRemove(key, "owner question")}>
          Remove question
        </Button>
      )}
    </div>
  );
}

export function FormatSource({ editor, path }: Props) {
  const { edit, error } = useDraftEdit(editor.draft, editor.onReplace);
  const current = at(editor.draft.value, path);
  const arg = [...path, "operation", "arguments", "format_from"];
  const selected = textValue(at(editor.draft.value, [...arg, "value"]));
  const spec = record(editor.draft.value.spec);
  const sources = Object.entries(record(spec.stages))
    .filter(([, stage]) => questionConsumer(stage) === path[2])
    .map(([name]) => name);
  function choose(name: string) {
    edit((doc) => {
      if (name) doc.setIn(arg, { source: "literal", value: name });
      else doc.deleteIn(arg);
      // The reader always declares both slots. Preserve their producer bindings.
      for (const slot of operationFor("openapi-diff@1")!.outputs) {
        const result = [...path, "result", "artifacts", slot.name];
        if (!doc.hasIn(result))
          doc.setIn(result, resultFor(slot, String(path[2])));
        doc.setIn([...result, "required"], !name);
      }
      if (name)
        for (const key of Object.keys(
          record(record(current).workflowOutputs),
        )) {
          const output = ["spec", "outputs", key];
          if (doc.hasIn(output)) doc.setIn([...output, "required"], false);
        }
    });
  }
  return (
    <Field
      label="Report format"
      className="studio-field"
      error={error || undefined}
      hint={
        sources.length || selected
          ? "Choosing a question makes both results and their mapped Workflow outputs optional."
          : "To offer a choice, connect a preceding owner question to this comparison."
      }
    >
      {(control) => (
        <select
          {...control}
          value={selected}
          onChange={(event) => choose(event.target.value)}
        >
          <option value="">Always produce both formats</option>
          {selected && !sources.includes(selected) && (
            <option value={selected} disabled>
              Check connection · {selected}
            </option>
          )}
          {sources.map((name) => (
            <option key={name} value={name}>
              Owner choice · {name}
            </option>
          ))}
        </select>
      )}
    </Field>
  );
}

export function CallTargets({ editor, path }: Props) {
  const actions = record(at(editor.draft.value, ["spec", "actions"]));
  return (
    <div className="studio-group">
      <strong>Choose a target by value</strong>
      <DraftField
        editor={editor}
        path={[...path, "call", "selector", "artifact"]}
        label="Decision file"
      />
      <DraftField
        editor={editor}
        path={[...path, "call", "selector", "field"]}
        label="Field"
      />
      {Object.entries(actions).map(([name, raw]) => {
        const target = record(raw);
        const kind = target.agent !== undefined ? "agent" : "workflow";
        return (
          <DraftField
            key={name}
            editor={editor}
            path={["spec", "actions", name, kind]}
            label={`${name} → ${kind === "agent" ? "Agent" : "Workflow"}`}
          />
        );
      })}
      <p className="ui-caption">
        These targets are shared by all calls in this Workflow.
      </p>
    </div>
  );
}
