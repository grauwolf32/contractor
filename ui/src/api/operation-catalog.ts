import catalog from "./generated/server-operations.json" with { type: "json" };

export interface Slot {
  name: string;
  required: boolean;
  types?: string[];
}
export type Operation = (typeof catalog)[number];
export const operations = catalog;
const byRef = new Map(operations.map((op) => [op.ref, op]));
export function operationFor(ref: unknown) {
  return typeof ref === "string" ? byRef.get(ref) : undefined;
}

// A wildcard alone accepts optional files alongside at least one required
// file. Alongside fixed slots, every additional named file must be required.
export function namedFiles(slots: Slot[]) {
  return slots.length > 1
    ? "One or more named files (all required)"
    : "Named files (at least one required)";
}
export function bindingLabel(op: Operation) {
  return op.binding === "string"
    ? "string literals or parameters"
    : op.binding + " only";
}
