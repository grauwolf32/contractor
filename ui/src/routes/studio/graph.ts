import {
  OUTCOMES,
  at,
  record,
  textValue,
  type Draft,
  type Path,
} from "./document";
import { continuation } from "./validation";
import { layoutGraph } from "./layout";

export interface StudioNode {
  id: string;
  path: Path;
  type: string;
  title: string;
  subtitle: string;
  x: number;
  y: number;
  removable?: boolean;
}
interface StudioEdge {
  from: string;
  to: string;
  label: string;
  type: "flow" | "wire" | "failure";
}
export const pathID = (path: Path) => JSON.stringify(path);
export interface StudioGraph {
  nodes: StudioNode[];
  edges: StudioEdge[];
}

export function buildGraph(draft: Draft): StudioGraph {
  const nodes: StudioNode[] = [],
    edges: StudioEdge[] = [],
    spec = record(draft.value.spec);
  const node = (
    path: Path,
    type: string,
    title: string,
    subtitle: string,
    removable = false,
  ) => {
    const result = {
      id: pathID(path),
      path,
      type,
      title,
      subtitle,
      x: 0,
      y: 0,
      removable,
    };
    nodes.push(result);
    return result.id;
  };
  const edge = (
    from: Path,
    to: Path,
    label: string,
    type: StudioEdge["type"] = "flow",
  ) => edges.push({ from: pathID(from), to: pathID(to), label, type });
  const files = (section: string) =>
    Object.entries(record(spec[section])).forEach(([name, value]) => {
      const row = record(value);
      const mediaTypes =
        row[draft.kind === "AuditProfile" ? "media_types" : "mediaTypes"];
      node(
        ["spec", section, name],
        section === "parameters"
          ? "parameter"
          : section === "inputs"
            ? "input"
            : "output",
        name,
        section === "parameters"
          ? row.required
            ? "Required parameter"
            : "Optional parameter"
          : Array.isArray(mediaTypes)
            ? mediaTypes.join(" · ")
            : "File format needed",
        true,
      );
    });
  if (draft.kind === "Workflow") {
    const stages = record(spec.stages),
      names = Object.keys(stages);
    files("inputs");
    files("parameters");
    const repeat = record(spec.repeat),
      body = Array.isArray(repeat.stages) ? repeat.stages : [];
    if (body.length) {
      edge(
        ["spec", "stages", textValue(body[0])],
        ["spec", "stages", textValue(repeat.onStop)],
        `stop: ${textValue(record(repeat.until).field)} = ${textValue(record(repeat.until).equals)}`,
      );
      edge(
        ["spec", "stages", textValue(body[body.length - 1])],
        ["spec", "stages", textValue(body[0])],
        `repeat · maximum ${textValue(repeat.maxIterations)}`,
      );
    }
    const actionNames = Object.keys(record(spec.actions));
    const actions = Object.values(record(spec.actions));
    const targetKind = actions.every((action) => record(action).workflow)
      ? "Workflow"
      : actions.every((action) => record(action).agent)
        ? "Agent"
        : "Mixed";
    names.forEach((name) => {
      const stage = record(stages[name]),
        path: Path = ["spec", "stages", name];
      const operation = textValue(record(stage.operation).ref);
      const executor =
        stage.call !== undefined
          ? `${targetKind} call · ${actionNames.join(", ")}`
          : stage.askHuman !== undefined
            ? "May ask owner · " + textValue(stage.planner)
            : operation === "human-input@1"
              ? "Ask owner · " + operation
              : operation || textValue(stage.planner) || "Executor needed";
      node(
        path,
        "stage",
        name,
        `${name === spec.entryStage ? "Entry · " : ""}${executor}`,
        true,
      );
      for (const outcome of OUTCOMES) {
        const raw = record(record(stage.on)[outcome]),
          action = continuation(raw);
        const attempt = raw.retry
          ? ` · retry ×${textValue(record(raw.retry).maxAttempts)}`
          : raw.escalate
            ? ` · escalate ×${textValue(record(raw.escalate).maxAttempts)}`
            : "";
        if (action.next !== undefined)
          edge(
            path,
            ["spec", "stages", textValue(action.next)],
            `${outcome}${attempt}`,
            outcome === "succeeded" ? "flow" : "failure",
          );
        else if (action.fail !== undefined)
          edge(path, ["failure"], `${outcome}${attempt}`, "failure");
      }
      for (const [binding, value] of Object.entries(
        record(record(stage.context).artifacts),
      )) {
        const wire = record(value);
        if (wire.namespace === "inputs")
          edge(["spec", "inputs", textValue(wire.name)], path, binding, "wire");
        else
          for (const producer of names) {
            if (producer === name) continue;
            const produces = Object.values(
              record(record(record(stages[producer]).result).artifacts),
            ).some((value) => {
              const from = record(record(value).from);
              return (
                from.namespace === wire.namespace && from.name === wire.name
              );
            });
            if (produces)
              edge(["spec", "stages", producer], path, binding, "wire");
          }
      }
      for (const [output, result] of Object.entries(
        record(stage.workflowOutputs),
      ))
        edge(path, ["spec", "outputs", output], textValue(result), "wire");
    });
    files("outputs");
    node(
      ["failure"],
      "failure",
      "Failure",
      "Shared terminal · retry limits stay on stages",
    );
    node(
      ["spec", "executionConfig"],
      "routing",
      "Execution defaults",
      "Planner and worker selections",
    );
  } else if (draft.kind === "AuditProfile") {
    files("inputs");
    Object.entries(record(spec.workflows)).forEach(([name, value]) => {
      const row = record(value),
        path: Path = ["spec", "workflows", name];
      node(path, "role", name, textValue(row.ref), true);
      for (const [binding, value] of Object.entries(record(row.inputs))) {
        const wire = record(value);
        if (wire.source === "audit-input")
          edge(["spec", "inputs", textValue(wire.name)], path, binding, "wire");
      }
    });
    for (const [key, title] of [
      ["initial_work", "Initial tasks"],
      ["hypotheses", "Hypotheses"],
      ["seed_source", "Assertion source"],
      ["continuation", "Continuation"],
    ] as const) {
      if (spec[key] !== undefined)
        node(["spec", key], key, title, "Edit in block YAML");
    }
    if (Array.isArray(spec.initial_work))
      spec.initial_work.forEach((work) =>
        edge(
          ["spec", "initial_work"],
          ["spec", "workflows", textValue(record(work).workflow)],
          textValue(record(work).key),
        ),
      );
    for (const key of ["seed_source", "continuation"])
      if (spec[key] !== undefined)
        edge(
          ["spec", key],
          ["spec", "workflows", textValue(record(spec[key]).workflow)],
          "Workflow",
        );
    node(
      ["spec", "limits"],
      "execution",
      "Execution limits",
      `${textValue(record(spec.limits).max_tasks)} tasks · ${textValue(record(spec.limits).batch_size)} per batch`,
    );
    node(
      ["spec", "policy"],
      "interaction",
      "Active operations",
      textValue(record(spec.policy).active_operations),
    );
  } else {
    node(
      ["metadata"],
      "agent",
      textValue(record(draft.value.metadata).name),
      textValue(spec.runtime),
    );
    for (const [key, title] of [
      ["instructions", "Instructions"],
      ["sandboxProfile", "Sandbox"],
      ["summarizer", "Summarizer"],
    ] as const) {
      if (
        spec.runtime === "tool@1" &&
        key !== "sandboxProfile" &&
        spec[key] === undefined
      )
        continue;
      node(
        ["spec", key],
        key,
        title,
        key === "summarizer"
          ? spec.summarizer === undefined
            ? "Disabled"
            : "Terminal summary"
          : textValue(spec[key]) ||
              textValue(record(spec[key]).ref) ||
              "Unconfigured",
      );
      edge(["spec", key], ["metadata"], title, "wire");
    }
    if (spec.runtime === "tool@1" || spec.execution !== undefined) {
      node(
        ["spec", "execution"],
        "toolExecution",
        "Tool execution",
        textValue(record(spec.execution).tool) ||
          "Configure operation and arguments",
      );
      edge(["spec", "execution"], ["metadata"], "Execution", "wire");
    }
    for (const key of ["toolsets", "skills"]) {
      const values = spec[key];
      if (!Array.isArray(values)) continue;
      values.forEach((value, index) => {
        node(
          ["spec", key, index],
          key === "toolsets" ? "toolset" : "skill",
          textValue(record(value).ref) ||
            textValue(record(value).name) ||
            `${key} ${index + 1}`,
          key === "toolsets" ? "Selected tools" : "Skill file",
          true,
        );
        edge(
          ["spec", key, index],
          ["metadata"],
          key === "toolsets" ? "Tools" : "Skill",
          "wire",
        );
      });
    }
  }
  return layoutGraph(
    {
      nodes,
      edges: edges.filter(
        (edge) =>
          nodes.some((node) => node.id === edge.from) &&
          nodes.some((node) => node.id === edge.to),
      ),
    },
    draft,
  );
}

export function nodeValue(draft: Draft, node: StudioNode): unknown {
  return at(draft.value, node.path);
}
