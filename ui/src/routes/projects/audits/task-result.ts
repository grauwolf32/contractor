import { readCheckResult } from "../../../modules/checks/results";
import type { ResearchTask } from "../../../modules/checks/research";

export function scopedTaskResult(text: string, task: ResearchTask) {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return undefined;
  }
  if (
    typeof value !== "object" ||
    value === null ||
    !("schema" in value) ||
    value.schema !== "contractor.audit.result.v1"
  )
    return undefined;
  const items = readCheckResult(text).filter(
    (item) => item.origin.task_id === task.document.task_id,
  );
  const item = items[0];
  const expected = task.document.hypothesis;
  if (
    items.length !== 1 ||
    !item ||
    item.origin.audit_id !== task.document.audit_id ||
    item.origin.hypothesis?.id !== expected?.id ||
    item.origin.hypothesis?.revision !== expected?.revision
  )
    throw new Error(
      "Saved result does not match this task's exact hypothesis context",
    );
  return item;
}

/** A batch remains one immutable artifact. Select its trusted Task member only
 * for display; downloading still returns the original exact bytes. */
export function taskResultPreview(text: string, taskId: string): string {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return text.slice(0, 32768);
  }
  if (
    typeof value !== "object" ||
    value === null ||
    !("schema" in value) ||
    value.schema !== "contractor.audit.result.v1" ||
    !("items" in value) ||
    !Array.isArray(value.items)
  ) {
    return text.slice(0, 32768);
  }
  const items = value.items.filter(
    (item: unknown) =>
      typeof item === "object" &&
      item !== null &&
      "origin" in item &&
      typeof item.origin === "object" &&
      item.origin !== null &&
      "task_id" in item.origin &&
      item.origin.task_id === taskId,
  );
  if (items.length !== 1)
    throw new Error("Saved result has no unique member for this task");
  return JSON.stringify(items[0], null, 2).slice(0, 32768);
}
