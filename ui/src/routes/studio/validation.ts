import { questionIssues, questionPathIssue, formatSource } from "./questions";
import { operationIssues } from "./operations";
import { MEDIA_TYPE_PATTERN } from "../../api/artifacts";
import {
  CONFIG_NAME_PATTERN,
  CONFIG_VERSION_PATTERN,
  isConfigSelector,
} from "../../api/workflows";
import {
  at,
  record,
  textValue,
  OUTCOMES,
  writesConflictReport,
  type Draft,
  type Path,
} from "./document";
import { schemaViolation } from "../../api/contract";
import { validateAdvanced } from "./advanced-validation";

export interface Problem {
  severity: "error" | "warning";
  path: Path;
  message: string;
}

export function continuation(value: unknown): Record<string, unknown> {
  const action = record(value);
  return Object.hasOwn(action, "retry")
    ? record(record(action.retry).then)
    : Object.hasOwn(action, "escalate")
      ? record(record(action.escalate).then)
      : action;
}
function nextStages(stage: unknown): string[] {
  return OUTCOMES.flatMap((outcome) => {
    const next = continuation(record(record(stage).on)[outcome]).next;
    return typeof next === "string" ? [next] : [];
  });
}

// Configuration names, versions and selectors follow the Server grammar
// (CONFIG_NAME_PATTERN, CONFIG_VERSION_PATTERN and isConfigSelector, held to
// api/testdata/v1alpha1/config-identity-cases.json).
const NAME_MESSAGE =
  "Use a name of at most 128 lowercase letters, digits, - and _, starting with a letter.";
const VERSION_MESSAGE =
  "Use a version of at most 64 letters, digits, ., _, + and -, starting with a letter or digit.";
const SELECTOR_MESSAGE = "Use a versioned selector such as worker@1.";

/**
 * Why a file slot's media types are refused, as the Server refuses them: one
 * or more canonical type/subtype values (MEDIA_TYPE_PATTERN), each listed
 * once, or the wildcard alone.
 */
function mediaTypesProblem(value: unknown): string | undefined {
  if (
    !Array.isArray(value) ||
    !value.length ||
    value.some(
      (type) =>
        typeof type !== "string" ||
        (type !== "*/*" && !MEDIA_TYPE_PATTERN.test(type)),
    )
  )
    return "Provide one or more lowercase media types such as text/plain, or */* for any file.";
  if (new Set(value).size !== value.length) return "List each media type once.";
  if (value.includes("*/*") && value.length > 1)
    return "*/* already accepts any file; remove the other media types.";
  return undefined;
}

/** Offline feedback for forms and graph edits. Only the Server resolves a Workflow. */
export function validateDraft(draft: Draft): Problem[] {
  const problems: Problem[] = [];
  const error = (path: Path, message: string) =>
    problems.push({ severity: "error", path, message });
  const requiredString = (path: Path) => {
    if (
      typeof at(draft.value, path) !== "string" ||
      !textValue(at(draft.value, path)).trim()
    )
      error(path, "A non-empty string is required.");
  };
  const selector = (path: Path) => {
    const value = at(draft.value, path);
    if (typeof value !== "string" || !isConfigSelector(value))
      error(path, SELECTOR_MESSAGE);
  };
  if (draft.value.apiVersion !== "contractor/v1alpha1")
    error(["apiVersion"], "Expected contractor/v1alpha1.");
  const name = at(draft.value, ["metadata", "name"]);
  if (typeof name !== "string" || !CONFIG_NAME_PATTERN.test(name))
    error(["metadata", "name"], NAME_MESSAGE);
  const version = at(draft.value, ["metadata", "version"]);
  if (typeof version !== "string" || !CONFIG_VERSION_PATTERN.test(version))
    error(["metadata", "version"], VERSION_MESSAGE);
  if (
    draft.value.spec === null ||
    typeof draft.value.spec !== "object" ||
    Array.isArray(draft.value.spec)
  )
    error(["spec"], "A spec mapping is required.");
  const spec = record(draft.value.spec);
  const slots = (path: Path, allowEmpty = true) => {
    const value = at(draft.value, path);
    if (value === undefined && allowEmpty) return;
    if (value === null || typeof value !== "object" || Array.isArray(value)) {
      error(path, "Expected a mapping.");
      return;
    }
    if (!allowEmpty && !Object.keys(record(value)).length)
      error(path, "At least one entry is required.");
    for (const [name, slot] of Object.entries(record(value))) {
      const p = [...path, name],
        row = record(slot);
      if (typeof row.required !== "boolean")
        error([...p, "required"], "Choose whether this file is required.");
      if (
        Object.hasOwn(row, "sourceScope") &&
        (draft.kind !== "Workflow" ||
          path.length !== 2 ||
          path[1] !== "inputs" ||
          name !== "rulepack" ||
          row.sourceScope !== "user" ||
          row.required !== false)
      )
        error(
          [...p, "sourceScope"],
          "Only an optional rulepack input may select the owner UserScope.",
        );
      const problem = mediaTypesProblem(row.mediaTypes);
      if (problem !== undefined) error([...p, "mediaTypes"], problem);
      if (
        draft.kind === "Workflow" &&
        !problem &&
        typeof row.required === "boolean"
      ) {
        const schema =
          path[1] === "outputs"
            ? "WorkflowOutputArtifactSlot"
            : path[1] === "inputs"
              ? "ArtifactSlot"
              : "StageResultArtifactSlot";
        if (schemaViolation(schema, row) !== undefined) {
          error(
            p,
            "Check the file settings. Only Workflow outputs accept primary and projectMaterial as booleans.",
          );
        }
      }
    }
  };
  if (draft.kind === "Workflow") {
    if (
      Object.hasOwn(spec, "stageTimeoutSeconds") &&
      schemaViolation("WorkflowStageTimeoutSeconds", spec.stageTimeoutSeconds)
    )
      error(
        ["spec", "stageTimeoutSeconds"],
        "Enter a whole number of seconds from 1 to 3600.",
      );
    if (spec.tokenBudget !== undefined) {
      const b = record(spec.tokenBudget);
      const maximum = b.maxTotalTokens,
        reserve =
          b.verificationReserve === undefined ? 0 : b.verificationReserve;
      if (
        !Number.isSafeInteger(maximum) ||
        Number(maximum) < 0 ||
        !Number.isSafeInteger(reserve) ||
        Number(reserve) < 0 ||
        Number(reserve) > Number(maximum)
      )
        error(
          ["spec", "tokenBudget"],
          "Use a nonnegative token limit with a verification reserve within that limit.",
        );
    }
    slots(["spec", "inputs"]);
    slots(["spec", "outputs"]);
    const stages = record(spec.stages),
      names = Object.keys(stages),
      entry = textValue(spec.entryStage);
    if (!names.length) error(["spec", "stages"], "Add at least one stage.");
    if (!Object.hasOwn(stages, entry))
      error(["spec", "entryStage"], "Entry stage must name an existing stage.");
    const actions = Object.keys(record(spec.actions));
    const calls = names.filter(
      (name) => record(stages[name]).call !== undefined,
    );
    if (spec.actions !== undefined || calls.length > 0) {
      if (actions.length < 1 || actions.length > 8 || calls.length === 0)
        error(["spec", "actions"], "Declare a call and one to eight choices.");
      for (const alias of actions) {
        const target = record(record(spec.actions)[alias]);
        if ((target.agent !== undefined) === (target.workflow !== undefined))
          error(
            ["spec", "actions", alias],
            "Choose exactly one agent or Workflow.",
          );
        else
          selector([
            "spec",
            "actions",
            alias,
            target.agent !== undefined ? "agent" : "workflow",
          ]);
      }
    }
    const decisions = names
      .map((name) => record(record(stages[name]).operation))
      .filter((op) => op.ref === "select-action@1")
      .map((op) => record(op.arguments));
    const coverageKeys = ["evidence", "calibration", "origins"];
    if (decisions.some((a) => coverageKeys.some((k) => k in a))) {
      const [first] = decisions;
      if (
        !first ||
        decisions.length !== 2 ||
        decisions.filter((a) => record(a.mode).value === "finish").length !==
          1 ||
        // The Server validates the calibration and origin groups. Locally
        // require the same nonempty literals at both exits.
        decisions.some((args) =>
          coverageKeys.some((key) => {
            const pin = record(args[key]);
            return (
              pin.source !== "literal" ||
              !textValue(pin.value) ||
              pin.value !== record(first[key]).value
            );
          }),
        )
      ) {
        error(
          ["spec", "stages"],
          "Pin the same evidence rule, calibration and check origins on selection and finish.",
        );
      }
    }
    const adjacency = new Map<string, string[]>();
    for (const [name, value] of Object.entries(stages)) {
      const stage = record(value),
        p: Path = ["spec", "stages", name];
      const operation = stage.operation !== undefined;
      const call = stage.call !== undefined;
      if (
        stage.tokenGrant !== undefined &&
        (spec.tokenBudget === undefined || call || operation)
      )
        error(
          [...p, "tokenGrant"],
          "Only a modeled stage within a budgeted workflow may reserve tokens.",
        );
      if (stage.tokenGrant !== undefined && !operation && !call) {
        const g = record(stage.tokenGrant),
          amounts = Object.entries(record(g.agents));
        if (
          !Number.isSafeInteger(g.planner) ||
          Number(g.planner) < 0 ||
          (g.verification !== undefined &&
            typeof g.verification !== "boolean") ||
          !g.agents ||
          typeof g.agents !== "object" ||
          Array.isArray(g.agents) ||
          amounts.some(
            ([name, n]) =>
              !Number.isSafeInteger(n) ||
              Number(n) <= 0 ||
              !Object.hasOwn(record(stage.agents), name),
          ) ||
          !Number.isSafeInteger(
            amounts.reduce((sum, [, n]) => sum + Number(n), Number(g.planner)),
          ) ||
          (g.planner === 0 && amounts.length === 0)
        )
          error(
            [...p, "tokenGrant"],
            "Provide an exact planner allowance and positive amounts for modeled agents.",
          );
      }
      if (stage.askHuman !== undefined) {
        for (const issue of questionIssues(record(stage.askHuman)))
          error([...p, "askHuman"], issue);
        if (
          operation ||
          call ||
          stage.planner !== "passthrough@1" ||
          stage.session === "shared" ||
          Object.keys(record(stage.agents)).length !== 1 ||
          names.length !== 1
        )
          error(
            [...p, "askHuman"],
            "Use one isolated passthrough author for owner questions.",
          );
      }
      if (call) {
        if (
          operation ||
          stage.planner !== undefined ||
          stage.agents !== undefined
        )
          error(
            [...p, "call"],
            "A workflow call cannot also select an operation, planner or agents.",
          );
        requiredString([...p, "call", "selector", "artifact"]);
        requiredString([...p, "call", "selector", "field"]);
      } else if (operation) {
        selector([...p, "operation", "ref"]);
        const issue = questionPathIssue(name, stages, spec);
        if (issue) error([...p, "operation"], issue);
        if (typeof record(stage.operation).ref === "string")
          for (const issue of operationIssues(stage))
            error([...p, "operation"], issue);
        if (record(stage.operation).ref === "apply-action-result@1") {
          const inputs = record(record(stage.context).artifacts);
          if (
            record(inputs.source).namespace !== "inputs" ||
            ("selection" in inputs &&
              record(inputs.selection).namespace !== "inputs")
          )
            error(
              [...p, "context", "artifacts"],
              "Use Workflow inputs for the source and retained selection.",
            );
          if (!spec.tokenBudget)
            error(
              ["spec", "tokenBudget"],
              "Set the token budget for this run.",
            );
        }
        if (record(stage.operation).ref === "select-action@1") {
          const args = record(record(stage.operation).arguments);
          const binding = record(args.strategy);
          if (
            binding.source !== "literal" ||
            ![
              "round-robin@1",
              "adaptive@1",
              "greedy@1",
              "epsilon-greedy@1",
              "explore-verify@1",
            ].includes(textValue(binding.value))
          )
            error(
              [...p, "operation", "arguments", "strategy"],
              "Pin a versioned action strategy.",
            );
          if (spec.tokenBudget === undefined)
            error(
              ["spec", "tokenBudget"],
              "Set the token budget for this run.",
            );
        }
      } else {
        requiredString([...p, "objective"]);
        selector([...p, "planner"]);
      }
      if (
        stage.session !== undefined &&
        !["isolated", "shared"].includes(textValue(stage.session))
      )
        error([...p, "session"], "Session must be isolated or shared.");
      const agents = Object.keys(record(stage.agents));
      if (!operation && !call && !agents.length)
        error([...p, "agents"], "Add at least one agent.");
      for (const agent of agents) selector([...p, "agents", agent, "template"]);
      slots([...p, "result", "artifacts"]);
      for (const [binding, value] of Object.entries(
        record(record(stage.context).artifacts),
      )) {
        const row = record(value);
        if (
          row.repeat === undefined &&
          (!textValue(row.namespace) ||
            !textValue(row.name) ||
            typeof row.required !== "boolean")
        )
          error(
            [...p, "context", "artifacts", binding],
            "A wire needs namespace, name and required.",
          );
        if (
          row.namespace === "inputs" &&
          !Object.hasOwn(record(spec.inputs), textValue(row.name))
        )
          error(
            [...p, "context", "artifacts", binding],
            "This workflow input is not declared.",
          );
      }
      const transitions = record(stage.on);
      const checkAction = (raw: unknown, path: Path, allowed: string[]) => {
        const action = record(raw),
          keys = Object.keys(action);
        if (keys.length !== 1 || !allowed.includes(keys[0]!)) {
          error(path, `Choose one of ${allowed.join(", ")}.`);
          return;
        }
        if (
          Object.hasOwn(action, "next") &&
          !Object.hasOwn(stages, textValue(action.next))
        )
          error([...path, "next"], "Transition target does not exist.");
        for (const type of ["retry", "escalate"]) {
          if (!Object.hasOwn(action, type)) continue;
          const branch = record(action[type]);
          if (
            !Number.isSafeInteger(branch.maxAttempts) ||
            Number(branch.maxAttempts) < (type === "retry" ? 2 : 1)
          )
            error(
              [...path, type, "maxAttempts"],
              `Must be at least ${type === "retry" ? 2 : 1}.`,
            );
          const then = record(branch.then),
            thenKeys = Object.keys(then);
          if (thenKeys.length !== 1 || !["next", "fail"].includes(thenKeys[0]!))
            error(
              [...path, type, "then"],
              "Continuation must select next or fail.",
            );
          else if (
            then.next !== undefined &&
            !Object.hasOwn(stages, textValue(then.next))
          )
            error(
              [...path, type, "then", "next"],
              "Transition target does not exist.",
            );
          if (type === "escalate" && !Object.hasOwn(branch, "executionConfig"))
            error(
              [...path, type, "executionConfig"],
              "An escalation execution configuration is required.",
            );
        }
      };
      for (const outcome of OUTCOMES) {
        if (outcome === "conflict" && !Object.hasOwn(transitions, outcome))
          continue;
        checkAction(
          transitions[outcome],
          [...p, "on", outcome],
          outcome === "succeeded"
            ? ["next", "succeed", "fail"]
            : outcome === "conflict"
              ? ["next", "fail"]
              : ["next", "retry", "escalate", "fail"],
        );
      }
      const targets = nextStages(stage);
      for (const target of targets) {
        const receiver = stages[target];
        if (
          at(receiver, ["operation", "ref"]) === "openapi-diff@1" &&
          formatSource(receiver) !== undefined &&
          formatSource(receiver) !== name
        )
          error(
            [...p, "on"],
            "This transition would bypass the owner question.",
          );
      }
      adjacency.set(
        name,
        targets.filter((target) => Object.hasOwn(stages, target)),
      );
    }
    const repeat = record(spec.repeat);
    const body = Array.isArray(repeat.stages) ? repeat.stages : [];
    if (
      typeof body[0] === "string" &&
      typeof repeat.onStop === "string" &&
      Object.hasOwn(stages, repeat.onStop)
    ) {
      adjacency.get(body[0])?.push(repeat.onStop);
    }
    const reached = new Set<string>(),
      visiting = new Set<string>(),
      visited = new Set<string>(),
      order: string[] = [];
    let cyclic = false;
    const walk = (name: string) => {
      if (visiting.has(name)) {
        cyclic = true;
        error(["spec", "stages", name, "on"], "Next transitions form a cycle.");
        return;
      }
      if (visited.has(name)) return;
      visiting.add(name);
      for (const target of adjacency.get(name) ?? []) walk(target);
      visiting.delete(name);
      visited.add(name);
      order.unshift(name);
    };
    names.forEach(walk);
    const reach = (name: string) => {
      if (reached.has(name)) return;
      reached.add(name);
      (adjacency.get(name) ?? []).forEach(reach);
    };
    if (Object.hasOwn(stages, entry)) reach(entry);
    names
      .filter((name) => !reached.has(name))
      .forEach((name) =>
        error(
          ["spec", "stages", name],
          "Stage is unreachable from entryStage.",
        ),
      );
    if (!cyclic && reached.has(entry))
      problems.push(...externalReadWarnings(stages, order, entry));
  } else if (draft.kind === "AgentTemplate") {
    requiredString(["spec", "description"]);
    selector(["spec", "runtime"]);
    selector(["spec", "sandboxProfile"]);
    if (spec.modelPolicy !== undefined)
      error(
        ["spec", "modelPolicy"],
        "Choose the model policy in Workflow executionConfig.",
      );
    if (spec.runtime !== "tool@1") {
      requiredString(["spec", "instructions", "ref"]);
    } else
      for (const key of ["modelPolicy", "instructions", "summarizer", "skills"])
        if (spec[key] !== undefined)
          error(["spec", key], "tool@1 forbids this field.");
    if (spec.summarizer !== undefined) {
      if (record(spec.summarizer).modelPolicy !== undefined)
        error(
          ["spec", "summarizer", "modelPolicy"],
          "Choose the model policy in Workflow executionConfig.",
        );
      requiredString(["spec", "summarizer", "instructions", "ref"]);
    }
    for (const key of ["toolsets", "skills"]) {
      if (key === "toolsets" && spec[key] === undefined)
        error(["spec", key], "Toolsets are required; use [] for none.");
      if (spec[key] !== undefined && !Array.isArray(spec[key]))
        error(["spec", key], "Expected a list.");
      if (Array.isArray(spec[key]))
        spec[key].forEach((_, index) =>
          key === "toolsets"
            ? selector(["spec", key, index, "ref"])
            : requiredString(["spec", key, index, "name"]),
        );
    }
    const tools = new Set<string>(),
      refs = new Set<string>(),
      skills = new Set<string>();
    if (Array.isArray(spec.toolsets))
      spec.toolsets.forEach((value, index) => {
        const toolset = record(value),
          path: Path = ["spec", "toolsets", index];
        const ref = textValue(toolset.ref);
        if (refs.has(ref))
          error([...path, "ref"], "Toolset selectors must be unique.");
        refs.add(ref);
        if (!Array.isArray(toolset.tools) || !toolset.tools.length)
          error([...path, "tools"], "Select at least one tool.");
        if (Array.isArray(toolset.tools))
          for (const tool of toolset.tools) {
            if (typeof tool !== "string" || !tool.trim())
              error(
                [...path, "tools"],
                "Tool names must be non-empty strings.",
              );
            else if (tools.has(tool))
              error(
                [...path, "tools"],
                `Tool ${tool} is selected more than once.`,
              );
            tools.add(textValue(tool));
          }
      });
    if (Array.isArray(spec.skills))
      spec.skills.forEach((value, index) => {
        const skill = record(value),
          path: Path = ["spec", "skills", index];
        if (skill.namespace !== "skills" || skill.revision !== undefined)
          error(path, "Skills select namespace skills and omit revision.");
        if (skills.has(textValue(skill.name)))
          error(path, "Skill names must be unique.");
        skills.add(textValue(skill.name));
      });
  } else {
    const violation = schemaViolation("AuditProgram", spec);
    if (violation) error(["spec"], violation);
    for (const name of Object.keys(record(spec.workflows)))
      selector(["spec", "workflows", name, "ref"]);
  }
  return [...problems, ...validateAdvanced(draft)];
}

// A project can already contain a file with the same name. This editor-only
// hint describes authored producers, never validity or resolved output slots.
function externalReadWarnings(
  stages: Record<string, unknown>,
  order: string[],
  entry: string,
): Problem[] {
  const warnings: Problem[] = [];
  const incoming = new Map<string, Set<string>>([[entry, new Set()]]);
  const key = (wire: Record<string, unknown>) =>
    JSON.stringify([wire.namespace, wire.name]);
  const results = (stage: unknown) =>
    record(record(record(stage).result).artifacts);
  const known = new Set(
    Object.values(stages).flatMap((stage) =>
      Object.values(results(stage)).flatMap((slot) => {
        const from = record(record(slot).from);
        return from.namespace && from.name ? [key(from)] : [];
      }),
    ),
  );
  for (const name of order) {
    const before = incoming.get(name);
    if (!before) continue;
    const stage = record(stages[name]);
    for (const [binding, value] of Object.entries(
      record(record(stage.context).artifacts),
    )) {
      const wire = record(value);
      if (
        wire.required === true &&
        wire.namespace !== "inputs" &&
        known.has(key(wire)) &&
        !before.has(key(wire))
      )
        warnings.push({
          severity: "warning",
          path: ["spec", "stages", name, "context", "artifacts", binding],
          message:
            "This file is not guaranteed to be written before this stage on every path. Check runtime/project context.",
        });
    }
    for (const outcome of OUTCOMES) {
      const target = textValue(continuation(record(stage.on)[outcome]).next);
      if (!Object.hasOwn(stages, target)) continue;
      const available = new Set(before);
      for (const [slot, value] of Object.entries(results(stage))) {
        if (
          (outcome === "succeeded" && record(value).required === true) ||
          (outcome === "conflict" &&
            slot === "report" &&
            writesConflictReport(stage))
        ) {
          available.add(key(record(record(value).from)));
        }
      }
      const previous = incoming.get(target);
      if (previous)
        for (const file of available)
          if (!previous.has(file)) available.delete(file);
      incoming.set(target, available);
    }
  }
  return warnings;
}
