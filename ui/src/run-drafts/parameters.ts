import type { WorkflowResource } from "../api/workflows";
type Slot = WorkflowResource["parameters"][string];

export function parameterHint(slot: Slot, withOptions = false) {
  const { minLength: min, maxLength: max } = slot;
  const length =
    min && max
      ? min === max
        ? `Exactly ${min} characters`
        : `${min}–${max} characters`
      : min
        ? `At least ${min} characters`
        : max
          ? `Up to ${max} characters`
          : undefined;
  return (
    [
      slot.description,
      length,
      withOptions &&
        slot.enum?.map((value) => value || "(empty string)").join(" / "),
    ]
      .filter(Boolean)
      .join(" · ") || undefined
  );
}

export function parameterSummary(slot: Slot) {
  return [
    slot.required ? "Required string" : "Optional string",
    parameterHint(slot, true),
  ]
    .filter(Boolean)
    .join(" · ");
}

export function parameterError(slot: Slot, value: string | undefined) {
  if (value === undefined)
    return slot.required ? "Required string parameter is missing." : undefined;
  if (value.includes("\0") || /[\uD800-\uDFFF]/u.test(value))
    return "Enter valid text without null characters.";
  if (slot.enum && !slot.enum.includes(value))
    return "Choose one of the listed values.";
  // The Server counts Unicode code points, not UTF-16 code units.
  if (slot.minLength || slot.maxLength) {
    const count = Array.from(value).length;
    if (slot.minLength && count < slot.minLength)
      return `Enter at least ${slot.minLength} characters (${count} entered).`;
    if (slot.maxLength && count > slot.maxLength)
      return `Enter at most ${slot.maxLength} characters (${count} entered).`;
  }
  return undefined;
}
