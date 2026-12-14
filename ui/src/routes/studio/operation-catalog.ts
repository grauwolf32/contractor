import catalog from "../../api/generated/server-operations.json";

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
