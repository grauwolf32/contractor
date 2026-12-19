import type { RuntimeLabelBinding } from "../../api/operations";

interface CoverageInput {
  required: boolean;
  selected: readonly string[];
  bindings: readonly RuntimeLabelBinding[];
  complete: boolean;
  failed: boolean;
}

/** Local configuration coverage only. Run admission and preparation are authoritative. */
export function mcpConnectionCoverage(input: CoverageInput) {
  if (!input.required)
    return {
      state: "not_required",
      ready: true,
      message: "No external tools required.",
    };
  if (input.failed)
    return {
      state: "unavailable",
      ready: false,
      message: "Connection choices could not be loaded. Retry before starting.",
    };
  if (!input.complete)
    return {
      state: "loading",
      ready: false,
      message: "Loading all connection choices…",
    };
  const byLabel = new Map(
    input.bindings.map((binding) => [binding.label, binding]),
  );
  if (
    !byLabel.has("default") ||
    input.selected.some((label) => !byLabel.has(label))
  ) {
    return {
      state: "unavailable",
      ready: false,
      message:
        "A retained label is unavailable. Review Runtime configuration before starting.",
    };
  }
  const explicit = input.selected
    .map((label) => byLabel.get(label)!)
    .filter((binding) => binding.summary.mcp.state !== "absent");
  const values = explicit.length ? explicit : [byLabel.get("default")!];
  const identities = new Set(
    values.map(({ summary }) =>
      summary.mcp.state === "configured"
        ? summary.mcp.valueDigest
        : summary.mcp.state,
    ),
  );
  if (identities.size > 1)
    return {
      state: "conflict",
      ready: false,
      message:
        "Selected labels specify different tool connections. Choose one connection or equal settings.",
    };
  const state = values[0]!.summary.mcp.state;
  if (state !== "configured")
    return {
      state,
      ready: false,
      message:
        state === "clear"
          ? "Selected settings clear the tool connection. Choose a configured connection."
          : "This Workflow needs a tool connection. Choose one or set it up in Operations.",
    };
  return {
    state: "configured",
    ready: true,
    message: explicit.length
      ? `Connection configured by ${explicit.map((binding) => binding.label).join(", ")}${explicit.length > 1 ? " (equal settings)" : ""}.`
      : "Connection inherited from the published default.",
  };
}
