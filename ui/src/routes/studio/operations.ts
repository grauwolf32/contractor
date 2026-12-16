import { questionDefaults, questionIssues } from "./questions";
import {
  editDraft,
  record,
  textValue,
  uniqueName,
  type Draft,
  type Path,
} from "./document";
import {
  type Operation,
  type Slot,
  operationFor,
} from "../../api/operation-catalog";

export function argumentFor(op: Operation, name: string) {
  if (op.ref === "human-input@1") {
    const { question, options, timeoutSeconds } = questionDefaults;
    return {
      source: "literal",
      value:
        name === "question"
          ? question
          : name === "options"
            ? options.join(",")
            : String(timeoutSeconds),
    };
  }
  if (op.ref === "manifest-check@1" && name === "mode")
    return { source: "literal", value: "exact" };
  return op.binding === "literal"
    ? { source: "literal", value: "" }
    : { source: "parameter", name };
}
export function resultFor(slot: Slot, stage: string) {
  return {
    required: true,
    mediaTypes: slot.types ?? ["*/*"],
    from: { namespace: stage, name: slot.name },
  };
}

// Only a new node gets suggested wires. Editing an existing node changes a
// single scalar and leaves even incompatible, unpublished fields intact.
export function addOperation(draft: Draft, op: Operation, alternative: number) {
  const spec = record(draft.value.spec);
  const stages = record(spec.stages);
  const base =
    op.ref === "human-input@1"
      ? "question"
      : op.ref === "parameter-to-artifact@1"
        ? "handoff"
        : "transform";
  const name = Object.hasOwn(stages, base) ? uniqueName(stages, base) : base;
  const path: Path = ["spec", "stages", name];
  const inputs = record(spec.inputs);
  const incoming: Record<string, unknown> = {};
  const group = op.inputs[alternative]!;
  for (const slot of group) {
    const key =
      slot.name === "*"
        ? (Object.keys(inputs).find(
            (name) =>
              !group.some((other) => other.name === name) &&
              (op.ref !== "document-compose@3" ||
                (name !== "materials" &&
                  record(inputs[name]).materialSet !== true)),
          ) ?? "source")
        : slot.name;
    if (slot.required || Object.hasOwn(inputs, key))
      incoming[key] = {
        namespace: "inputs",
        name: key,
        required: slot.required || record(inputs[key]).required === true,
      };
  }
  const stage = {
    objective: op.purpose,
    operation: {
      ref: op.ref,
      arguments: Object.fromEntries(
        op.arguments
          .filter((s) => s.required)
          .map((s) => [s.name, argumentFor(op, s.name)]),
      ),
    },
    context: { artifacts: incoming },
    result: {
      artifacts: Object.fromEntries(
        op.outputs
          .filter((s) => s.required)
          .map((s) => [s.name, resultFor(s, name)]),
      ),
    },
    on: {
      succeeded: { succeed: {} },
      failed: { fail: {} },
      interrupted: { fail: {} },
    },
  };
  return {
    path,
    draft: editDraft(draft, (doc) => {
      doc.setIn(path, stage);
      if (!Object.keys(stages).length) doc.setIn(["spec", "entryStage"], name);
    }),
  };
}

function matches(slots: Slot[], wires: Record<string, unknown>) {
  if (slots.some((slot) => slot.name === "*")) {
    const fixed = slots.filter((slot) => slot.name !== "*");
    const extra = Object.keys(wires).filter(
      (name) => !fixed.some((slot) => slot.name === name),
    );
    const required = (name: string) => record(wires[name]).required === true;
    if (!fixed.length) return extra.some(required);
    return (
      fixed.every((slot) => required(slot.name)) &&
      extra.length > 0 &&
      extra.every(required)
    );
  }
  return (
    Object.keys(wires).every((name) =>
      slots.some((slot) => slot.name === name),
    ) &&
    slots.every(
      (slot) => !slot.required || record(wires[slot.name]).required === true,
    )
  );
}

// Keep conditional domain rules and publication checks on the Server.
export function operationIssues(stage: Record<string, unknown>): string[] {
  const selection = record(stage.operation);
  const op = operationFor(selection.ref);
  if (!op)
    return [
      "This operation is missing from this build. Check the exact name and version.",
    ];
  const issues: string[] = [];
  if (
    [
      "planner",
      "agents",
      "instructions",
      "call",
      "scanPlan",
      "scanPreparation",
    ].some((key) => Object.hasOwn(stage, key)) ||
    stage.session === "shared" ||
    record(stage.context).workspace !== undefined
  )
    issues.push(
      "Remove Planner, Worker, workspace or call settings from this operation.",
    );
  if (!op.conflict && record(stage.on).conflict !== undefined)
    issues.push("This operation does not accept a conflict transition.");
  const incoming = record(record(stage.context).artifacts);
  const mode = record(record(selection.arguments).mode).value;
  const manifest = op.ref === "manifest-check@1";
  const wires =
    manifest && mode === "subset" && Object.hasOwn(incoming, "manifest")
      ? {
          ...incoming,
          manifest: { ...record(incoming.manifest), required: true },
        }
      : incoming;
  const selected =
    op.ref === "document-compose@3" && Object.hasOwn(incoming, "materials");
  if (
    !(selected
      ? matches(op.inputs[0]!, incoming)
      : op.inputs.some((group) => matches(group, wires)))
  )
    issues.push(
      "Check incoming file names and required flags against the selected inputs.",
    );
  const args = record(selection.arguments);
  if (
    (manifest && mode !== "exact" && mode !== "subset") ||
    selection.arguments == null ||
    Object.keys(args).some(
      (key) => !op.arguments.some((s) => s.name === key),
    ) ||
    op.arguments.some(({ name, required }) => {
      if (!Object.hasOwn(args, name)) return required;
      const arg = record(args[name]);
      return (
        (op.binding !== "string" && arg.source !== op.binding) ||
        (arg.source === "parameter"
          ? !textValue(arg.name)
          : arg.source !== "literal" ||
            typeof arg.value !== "string" ||
            (required && !arg.value))
      );
    })
  )
    issues.push("Check argument names, values and binding sources.");
  if (op.ref === "human-input@1") {
    const timeout = textValue(record(args.timeout_seconds).value);
    issues.push(
      ...questionIssues(
        {
          question: record(args.question).value,
          options: textValue(record(args.options).value).split(","),
          timeoutSeconds:
            String(Number(timeout)) === timeout ? Number(timeout) : undefined,
        },
        true,
      ),
    );
  }
  const outputs = record(record(stage.result).artifacts);
  const conditional =
    op.ref === "openapi-diff@1" && Object.hasOwn(args, "format_from");
  if (
    record(stage.result).artifacts == null ||
    (conditional
      ? Object.keys(outputs).length !== op.outputs.length ||
        op.outputs.some((slot) => record(outputs[slot.name]).required !== false)
      : !matches(op.outputs, outputs)) ||
    op.outputs.some((slot: Slot) => {
      if (!Object.hasOwn(outputs, slot.name)) return false;
      const row = record(outputs[slot.name]);
      return (
        !record(row.from).namespace ||
        !record(row.from).name ||
        !Array.isArray(row.mediaTypes) ||
        row.mediaTypes.some((type) => slot.types && !slot.types.includes(type))
      );
    })
  )
    issues.push(
      "Check result names, required flags, media types and producer bindings.",
    );
  return issues;
}
