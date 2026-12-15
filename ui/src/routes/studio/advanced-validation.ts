import { CONFIG_NAME_PATTERN, isConfigSelector } from "../../api/workflows";
import { record, textValue, type Draft, type Path } from "./document";
import type { Problem } from "./validation";

const toolName = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/;
const bytes = (value: string) => new TextEncoder().encode(value).length;
// WSP-R185 reserves one generated filename, including a longest extension.
const setMemberSuffix = "/material-" + "0".repeat(64) + ".json";
const mapping = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const bindingName = (value: unknown): value is string =>
  typeof value === "string" &&
  bytes(value) > 0 &&
  bytes(value) <= 128 &&
  value.trim() === value &&
  ![...value].some((char) => [0, 9, 10, 13].includes(char.charCodeAt(0)));

/**
 * The workspace target rule (WSP-R13): "" for the workspace root or an NFC
 * relative POSIX directory of at most 1024 UTF-8 bytes and 32 components
 * without empty, ".", ".." or control-character components, backslash, URI or
 * Windows drive (an ASCII letter and a colon). The Server and the Runtime
 * apply the same rule; api/testdata/v1alpha1/workspace-path-cases.json pins
 * all three.
 */
function isWorkspaceTarget(target: string): boolean {
  if (target === "") return true;
  const parts = target.split("/");
  return (
    target === target.normalize("NFC") &&
    bytes(target) <= 1024 &&
    !target.startsWith("/") &&
    !target.includes("\\") &&
    ![...target].some(
      (char) => char.charCodeAt(0) < 32 || char.charCodeAt(0) === 127,
    ) &&
    !target.includes("://") &&
    !/^[A-Za-z]:/.test(target) &&
    parts.length <= 32 &&
    !parts.some((part) => ["", ".", ".."].includes(part))
  );
}

// Only the entry operation reads the selected string. Other operations
// consume the resulting Run artifact. The Server resolves template arguments
// and validates the parameter's actual bytes when executing the Run.
function validateResearchInput(
  spec: Record<string, unknown>,
  stage: Record<string, unknown>,
  path: Path,
  error: (path: Path, message: string) => void,
) {
  if (path[2] !== "handoff" || spec.entryStage !== "handoff")
    error(
      [...path, "operation", "ref"],
      "Use parameter-to-artifact@1 only in the handoff entry stage.",
    );
  const args = record(record(stage.operation).arguments);
  const binding = record(args.collected);
  const name = binding.name;
  if (
    Object.keys(args).length !== 1 ||
    binding.source !== "parameter" ||
    !bindingName(name) ||
    Object.keys(binding).length !== 2 ||
    !Object.hasOwn(record(spec.parameters), name)
  )
    error(
      [...path, "operation", "arguments"],
      "Bind collected directly to a declared string parameter, without conversion or a default.",
    );
  if (bindingName(name)) {
    const parameter = record(record(spec.parameters)[name]);
    if (
      parameter.required !== true ||
      Object.keys(parameter).some(
        (key) =>
          ![
            "required",
            "description",
            "minLength",
            "maxLength",
            "enum",
          ].includes(key),
      )
    )
      error(
        ["spec", "parameters", name],
        "Declare the input as a required string parameter.",
      );
  }
  const context = record(stage.context);
  const nonempty = (value: unknown) =>
    value !== undefined && (!mapping(value) || Object.keys(value).length !== 0);
  if (
    (stage.context !== undefined && !mapping(stage.context)) ||
    nonempty(context.artifacts) ||
    context.workspace !== undefined ||
    context.documents !== undefined
  )
    error(
      [...path, "context"],
      "The handoff reads a parameter and takes no input files.",
    );
  if (
    stage.planner !== undefined ||
    nonempty(stage.agents) ||
    stage.instructions !== undefined ||
    stage.session === "shared" ||
    record(stage.on).summarized !== undefined
  )
    error(
      [...path, "operation"],
      "Use an isolated Server operation without a planner, agents, instructions or summarization.",
    );
  const results = record(record(stage.result).artifacts);
  const result = record(results.collected);
  const from = record(result.from);
  if (
    Object.keys(results).length !== 1 ||
    result.required !== true ||
    !Array.isArray(result.mediaTypes) ||
    result.mediaTypes.length !== 1 ||
    result.mediaTypes[0] !== "application/json" ||
    from.namespace !== "handoff" ||
    from.name !== "collected"
  )
    error(
      [...path, "result", "artifacts"],
      "Require just the collected JSON result from handoff/collected.",
    );
  if (nonempty(stage.workflowOutputs))
    error(
      [...path, "workflowOutputs"],
      "Keep the handoff within this Run. Remove its workflow output mappings.",
    );
  if (
    stage.actionGate !== undefined ||
    stage.resultGate !== undefined ||
    typeof record(record(stage.on).succeeded).next !== "string"
  )
    error(
      [...path, "on", "succeeded"],
      "Continue directly to the next stage without an action or result gate.",
    );
}

/** Check input shapes and form controls. The catalog resolves execution selections. */
export function validateAdvanced(draft: Draft): Problem[] {
  const problems: Problem[] = [];
  const error = (path: Path, message: string) =>
    problems.push({ path, message, severity: "error" });
  const map = (value: unknown, path: Path) => {
    if (!mapping(value)) {
      error(path, "Expected a mapping.");
      return false;
    }
    return true;
  };
  const selection = (value: unknown, path: Path, allowClear: boolean) => {
    if (!map(value, path)) return;
    const row = record(value);
    if (!Object.keys(row).length)
      error(path, "Remove the empty selection to inherit its defaults.");
    for (const key of [
      "modelPolicy",
      "summarizerModelPolicy",
      "compactorModelPolicy",
      "llmGateway",
    ]) {
      const value = row[key];
      if (
        Object.hasOwn(row, key) &&
        (typeof value !== "string" || !isConfigSelector(value))
      )
        error([...path, key], "Use a non-null versioned selector.");
    }
    // An LLM credential ID uses the configuration name grammar.
    if (
      Object.hasOwn(row, "credential") &&
      !(allowClear && row.credential === null) &&
      (typeof row.credential !== "string" ||
        !CONFIG_NAME_PATTERN.test(row.credential))
    )
      error(
        [...path, "credential"],
        allowClear
          ? "Use a credential ID, omit to inherit, or null to clear."
          : "Use a credential ID or omit to inherit; null is escalation-only.",
      );
  };
  const stageSelections = (value: unknown, path: Path, allowClear: boolean) => {
    if (!map(value, path)) return;
    const row = record(value);
    if (Object.hasOwn(row, "planner"))
      selection(row.planner, [...path, "planner"], allowClear);
    if (Object.hasOwn(row, "agents") && map(row.agents, [...path, "agents"])) {
      for (const [name, value] of Object.entries(record(row.agents))) {
        selection(value, [...path, "agents", name], allowClear);
      }
    }
  };
  const spec = record(draft.value.spec);
  if (draft.kind === "Workflow") {
    const stages = record(spec.stages),
      configPath = ["spec", "executionConfig"];
    if (
      Object.hasOwn(spec, "executionConfig") &&
      map(spec.executionConfig, configPath)
    ) {
      const config = record(spec.executionConfig);
      for (const key of ["planner", "workers"])
        if (Object.hasOwn(config, key))
          selection(config[key], [...configPath, key], false);
      if (
        Object.hasOwn(config, "stages") &&
        map(config.stages, [...configPath, "stages"])
      )
        for (const [name, value] of Object.entries(record(config.stages))) {
          stageSelections(value, [...configPath, "stages", name], false);
        }
    }
    const handoff = record(record(stages.handoff).operation);
    const privateParameter =
      handoff.ref === "parameter-to-artifact@1"
        ? record(record(handoff.arguments).collected).name
        : undefined;
    for (const [name, value] of Object.entries(stages)) {
      const stage = record(value),
        p: Path = ["spec", "stages", name],
        context = record(stage.context),
        workspace = context.workspace;
      const operation = record(stage.operation);
      if (operation.ref === "parameter-to-artifact@1")
        validateResearchInput(spec, stage, p, error);
      else if (bindingName(privateParameter)) {
        for (const [arg, value] of Object.entries(
          record(operation.arguments),
        )) {
          const binding = record(value);
          if (
            binding.source === "parameter" &&
            binding.name === privateParameter
          )
            error(
              [...p, "operation", "arguments", arg],
              "Only the handoff may read the selected parameter.",
            );
        }
      }
      if (Object.hasOwn(stage, "executionConfig"))
        error(
          [...p, "executionConfig"],
          "Put stage overrides under spec.executionConfig.stages.<stage>.",
        );
      for (const outcome of ["failed", "interrupted", "summarized"]) {
        const action = record(record(record(stage.on)[outcome]).escalate);
        if (!Object.hasOwn(action, "executionConfig")) continue;
        const path = [...p, "on", outcome, "escalate", "executionConfig"],
          config = record(action.executionConfig);
        if (!map(action.executionConfig, path)) continue;
        for (const key of Object.keys(config))
          if (!["planner", "agents"].includes(key) && !key.startsWith("x-"))
            error([...path, key], "Unknown escalation configuration field.");
        const inline =
          Object.hasOwn(config, "planner") || Object.hasOwn(config, "agents");
        if (!inline)
          error(path, "Provide inline planner and/or agents selections.");
        if (inline) stageSelections(config, path, true);
      }
      const hasDocument = Object.hasOwn(context, "documents");
      if (hasDocument && !Object.hasOwn(context, "workspace"))
        error(
          [...p, "context", "documents"],
          "A prepared document requires a workspace.",
        );
      if (
        !Object.hasOwn(context, "workspace") ||
        !map(workspace, [...p, "context", "workspace"])
      )
        continue;
      const w = record(workspace),
        path = [...p, "context", "workspace"],
        inputs = record(context.artifacts),
        targets: string[] = [];
      if (!["direct", "overlay"].includes(textValue(w.mode)))
        error([...path, "mode"], "Workspace mode must be direct or overlay.");
      if (
        (w.sources !== undefined &&
          (!Array.isArray(w.sources) || w.sources.length > 32)) ||
        ![w.sources, w.files, w.sets].some(
          (list) => Array.isArray(list) && list.length,
        )
      )
        error(
          [...path, "sources"],
          "Provide a source, file or material set. Use at most 32 ZIP sources.",
        );
      if (Array.isArray(w.sources))
        w.sources.slice(0, 32).forEach((source, index) => {
          const s = record(source),
            sp = [...path, "sources", index];
          if (!map(source, sp)) return;
          if (
            typeof s.artifact !== "string" ||
            !Object.hasOwn(inputs, s.artifact)
          )
            error([...sp, "artifact"], "Choose a declared stage input alias.");
          const target = s.target;
          if (typeof target !== "string" || !isWorkspaceTarget(target))
            error(
              [...sp, "target"],
              "Use a normalized relative POSIX directory, or an empty root target.",
            );
          if (typeof target === "string") {
            if (
              targets.some(
                (other) =>
                  target === other ||
                  target === "" ||
                  other === "" ||
                  target.startsWith(`${other}/`) ||
                  other.startsWith(`${target}/`),
              )
            )
              error(
                [...sp, "target"],
                "Workspace source targets must be unique and non-overlapping.",
              );
            targets.push(target);
          }
        });
      if (
        hasDocument ||
        Object.hasOwn(w, "files") ||
        Object.hasOwn(w, "sets")
      ) {
        const bindings = new Set<string>();
        const checkInput = (alias: unknown, where: Path) => {
          if (typeof alias !== "string" || !Object.hasOwn(inputs, alias)) {
            error(where, "Choose a declared stage input alias.");
            return;
          }
          const input = record(inputs[alias]);
          const key = JSON.stringify([input.namespace, input.name]);
          if (bindings.has(key))
            error(
              where,
              "Use a different input for each source, state, file and document.",
            );
          bindings.add(key);
        };
        if (Array.isArray(w.sources))
          w.sources
            .slice(0, 32)
            .forEach((source, i) =>
              checkInput(record(source).artifact, [
                ...path,
                "sources",
                i,
                "artifact",
              ]),
            );
        if (w.state !== undefined)
          checkInput(record(w.state).artifact, [...path, "state", "artifact"]);
        const paths: string[] = [];
        const outputs = new Set<string>();
        for (const group of ["files", "sets"] as const) {
          if (!Object.hasOwn(w, group)) continue;
          const files = w[group];
          if (!Array.isArray(files) || !files.length || files.length > 32)
            error([...path, group], "Provide between 1 and 32 entries.");
          else {
            files.forEach((value, i) => {
              const file = record(value),
                fp = [...path, group, i],
                target = file.target;
              checkInput(file.artifact, [...fp, "artifact"]);
              if (Object.hasOwn(file, "output")) {
                const output = textValue(file.output);
                if (
                  group !== "files" ||
                  !bindingName(file.output) ||
                  outputs.has(output) ||
                  !Object.hasOwn(record(record(stage.result).artifacts), output)
                )
                  error(
                    [...fp, "output"],
                    "Choose a distinct stage result for this file.",
                  );
                outputs.add(output);
              }
              if (
                typeof target !== "string" ||
                !target ||
                !isWorkspaceTarget(target)
              )
                error([...fp, "target"], "Use a nonempty relative file path.");
              else if (
                group === "sets" &&
                !isWorkspaceTarget(target + setMemberSuffix)
              )
                error(
                  [...fp, "target"],
                  "Leave room for material filenames. Use at most 31 directories and 945 UTF-8 bytes.",
                );
              else {
                if (
                  paths.some(
                    (other) =>
                      other === target ||
                      other.startsWith(target + "/") ||
                      target.startsWith(other + "/"),
                  )
                )
                  error(
                    [...fp, "target"],
                    "File and material set paths must be unique and non-overlapping.",
                  );
                paths.push(target);
              }
            });
          }
        }
        if (hasDocument) {
          const docs = context.documents,
            dp = [...p, "context", "documents"];
          if (!Array.isArray(docs) || docs.length !== 1)
            error(dp, "Prepare one OpenAPI or LikeC4 document.");
          else {
            const doc = record(docs[0]);
            checkInput(doc.artifact, [...dp, 0, "artifact"]);
            if (!(
              (doc.toolset === "openapi@1" && doc.target === "openapi") ||
              (doc.toolset === "likec4@1" && doc.target === "architecture")
            ))
              error(
                dp,
                "Choose the openapi output for OpenAPI or architecture for LikeC4.",
              );
            if (outputs.has(textValue(doc.target)))
              error(
                dp,
                "Use separate results for the document and editable files.",
              );
          }
        }
      }
      if (Object.hasOwn(w, "state") && map(w.state, [...path, "state"])) {
        const alias = record(w.state).artifact;
        if (typeof alias !== "string" || !Object.hasOwn(inputs, alias))
          error(
            [...path, "state", "artifact"],
            "Choose a declared stage input alias.",
          );
      }
      if (Object.hasOwn(w, "export") && map(w.export, [...path, "export"])) {
        for (const key of ["state", "diff"])
          if (!bindingName(record(w.export)[key]))
            error([...path, "export", key], "Choose a result name.");
      }
    }
  } else if (draft.kind === "AgentTemplate") {
    if (spec.runtime !== "tool@1") {
      if (Object.hasOwn(spec, "execution"))
        error(
          ["spec", "execution"],
          "Tool execution is only supported by tool@1.",
        );
    } else {
      const path = ["spec", "execution"],
        row = record(spec.execution);
      if (map(spec.execution, path)) {
        if (!toolName.test(textValue(row.tool)))
          error(
            [...path, "tool"],
            "Use a tool identifier of up to 64 characters.",
          );
        if (
          !bindingName(row.resultArtifact) ||
          textValue(row.resultArtifact).startsWith("tool-invocation.")
        )
          error(
            [...path, "resultArtifact"],
            "Use a result binding name outside the reserved tool-invocation namespace.",
          );
        if (
          !Number.isInteger(row.timeoutSeconds) ||
          Number(row.timeoutSeconds) < 1 ||
          Number(row.timeoutSeconds) > 3600
        )
          error(
            [...path, "timeoutSeconds"],
            "Timeout must be an integer from 1 to 3600 seconds.",
          );
        if (map(row.arguments, [...path, "arguments"])) {
          if (Object.keys(record(row.arguments)).length > 32)
            error([...path, "arguments"], "At most 32 arguments are allowed.");
          for (const [name, value] of Object.entries(record(row.arguments))) {
            const p = [...path, "arguments", name],
              arg = record(value);
            if (!toolName.test(name))
              error(p, "Use an argument identifier of up to 64 characters.");
            if (!map(value, p)) continue;
            const literal = arg.source === "literal",
              parameter = arg.source === "parameter",
              keys = Object.keys(arg),
              allowed = parameter
                ? ["source", "name", "parse", "default", "optional"]
                : arg.source === "artifact"
                  ? ["source", "name", "optional"]
                  : ["source", literal ? "value" : "name"];
            if (
              keys.some((key) => !allowed.includes(key)) ||
              !keys.includes("source") ||
              !keys.includes(literal ? "value" : "name")
            )
              error(
                p,
                "Each argument needs exactly a source and its payload; parameters accept parse/default; parameter and artifact bindings accept optional true.",
              );
            if (
              keys.includes("optional") &&
              (!["artifact", "parameter"].includes(String(arg.source)) ||
                arg.optional !== true)
            )
              error(
                [...p, "optional"],
                "Only parameter and artifact bindings accept optional true.",
              );
            if (parameter) {
              if (keys.includes("parse") && arg.parse !== "integer")
                error(
                  [...p, "parse"],
                  "Choose the explicit integer parser or omit parse.",
                );
              if (keys.includes("default")) {
                const value = arg.default;
                const valid =
                  arg.parse === "integer"
                    ? typeof value === "number" &&
                      Number.isSafeInteger(value) &&
                      value >= 0
                    : typeof value === "string" && bytes(value) <= 8192;
                if (!valid)
                  error(
                    [...p, "default"],
                    "Use a bounded default of the projected parameter type.",
                  );
              }
            }
            if (literal) {
              const value = arg.value;
              if (!(
                typeof value === "boolean" ||
                (typeof value === "string" && bytes(value) <= 8192) ||
                (typeof value === "number" &&
                  Number.isFinite(value) &&
                  Math.abs(value) <= Number.MAX_SAFE_INTEGER)
              ))
                error(
                  [...p, "value"],
                  "Use a bounded non-null string, number or boolean literal.",
                );
            } else if (
              !["parameter", "artifact"].includes(textValue(arg.source))
            )
              error([...p, "source"], "Choose parameter, artifact or literal.");
            else if (!bindingName(arg.name))
              error(
                [...p, "name"],
                "Use a non-empty binding name of up to 128 bytes without surrounding whitespace or control characters.",
              );
          }
        }
      }
      const toolsets = spec.toolsets;
      if (
        spec.sandboxProfile !== "local-workdir@1" ||
        !Array.isArray(toolsets) ||
        toolsets.length !== 1 ||
        !Array.isArray(record(toolsets[0]).tools) ||
        (record(toolsets[0]).tools as unknown[]).length !== 1 ||
        (record(toolsets[0]).tools as unknown[])[0] !== row.tool
      )
        error(
          ["spec", "toolsets"],
          "tool@1 requires local-workdir@1 and one selected tool matching execution.tool.",
        );
    }
    if (Object.hasOwn(record(spec.summarizer), "contextWindowRatio")) {
      const ratio = record(spec.summarizer).contextWindowRatio;
      if (
        typeof ratio !== "number" ||
        !Number.isFinite(ratio) ||
        ratio <= 0 ||
        ratio >= 1
      )
        error(
          ["spec", "summarizer", "contextWindowRatio"],
          "Context window ratio must be greater than 0 and less than 1.",
        );
    }
    if (
      Object.hasOwn(record(spec.summarizer), "includeReasoning") &&
      typeof record(spec.summarizer).includeReasoning !== "boolean"
    )
      error(
        ["spec", "summarizer", "includeReasoning"],
        "Include model reasoning must be true or false.",
      );
  }
  return problems;
}
