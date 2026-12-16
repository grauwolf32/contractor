import { schemaViolation } from "../../api/contract";
import { at, record, textValue } from "./document";

export const formats = ["markdown", "json", "both"];
export const questionDefaults = {
  question: "Which report format?",
  options: formats,
  timeoutSeconds: 3600,
};

export function questionIssues(form: Record<string, unknown>, direct = false) {
  const issues: string[] = [];
  const { question, options, timeoutSeconds, maxQuestions } = form;
  if (
    typeof question !== "string" ||
    !question.trim() ||
    new TextEncoder().encode(question).length > 2048
  )
    issues.push("Enter a question of up to 2,048 UTF-8 bytes.");
  if (
    !Array.isArray(options) ||
    options.length < 2 ||
    options.length > 8 ||
    new Set(options).size !== options.length ||
    options.some(
      (option) =>
        schemaViolation("HumanInputChoice", option) !== undefined ||
        (direct && !formats.includes(option)),
    )
  )
    issues.push(
      direct
        ? "Choose at least two distinct report formats."
        : "Enter 2–8 different choices of up to 64 characters. Start with a letter or digit and use only letters, digits, dots, underscores or hyphens.",
    );
  if (
    typeof timeoutSeconds !== "number" ||
    !Number.isInteger(timeoutSeconds) ||
    timeoutSeconds < 1 ||
    timeoutSeconds > 86400
  )
    issues.push("Allow 1–86,400 whole seconds for a reply.");
  if (maxQuestions !== undefined && maxQuestions !== 1 && maxQuestions !== 2)
    issues.push("Choose one or two questions.");
  return issues;
}

export function formatSource(stage: unknown) {
  return at(stage, ["operation", "arguments", "format_from", "value"]);
}

export function questionConsumer(stage: unknown) {
  return at(stage, ["operation", "ref"]) === "human-input@1"
    ? textValue(at(stage, ["on", "succeeded", "next"]))
    : "";
}

export function questionPathIssue(
  name: string,
  stages: Record<string, unknown>,
  spec: Record<string, unknown>,
) {
  const stage = stages[name];
  const operation = at(stage, ["operation", "ref"]);
  if (operation === "human-input@1") {
    const next = stages[questionConsumer(stage)];
    if (
      !at(stage, ["on", "failed", "fail"]) ||
      !at(stage, ["on", "interrupted", "fail"])
    )
      return "End a failed or interrupted question with a failure.";
    if (
      at(next, ["operation", "ref"]) !== "openapi-diff@1" ||
      formatSource(next) !== name
    )
      return "Connect success to an OpenAPI comparison and select this question as its format source.";
  }
  if (operation === "openapi-diff@1" && formatSource(stage) !== undefined) {
    const from = textValue(formatSource(stage));
    if (
      !from ||
      spec.entryStage === name ||
      questionConsumer(stages[from]) !== name
    )
      return "The selected owner question must lead directly to this comparison.";
    if (
      Object.keys(record(record(stage).workflowOutputs)).some(
        (output) => at(spec, ["outputs", output, "required"]) !== false,
      )
    )
      return "Make the mapped Workflow outputs optional for an owner choice.";
  }
  return undefined;
}
