import { isMap, isScalar, type Document } from "yaml";
import type { Path } from "./document";

/** Removing the last override restores inheritance rather than emitting {}. */
export function setSelectionField(
  document: Document,
  path: Path,
  field: string,
  value: string | null | undefined,
) {
  if (value === undefined || value === "") {
    document.deleteIn([...path, field]);
    // Stop at the execution block. Its parent can be a Stage or transition.
    const root = path.lastIndexOf("executionConfig");
    if (root < 0) return;
    for (let depth = path.length; depth > root; depth--) {
      const current = path.slice(0, depth);
      const value = document.getIn(current, true);
      if (!isMap(value) || value.items.length > 0) break;
      document.deleteIn(current);
    }
  } else document.setIn([...path, field], value);
}

export function setArgumentSource(
  document: Document,
  path: Path,
  source: string,
) {
  document.setIn([...path, "source"], source);
  if (source === "literal") {
    document.deleteIn([...path, "name"]);
    if (!document.hasIn([...path, "value"]))
      document.setIn([...path, "value"], "");
  } else {
    document.deleteIn([...path, "value"]);
    if (!document.hasIn([...path, "name"]))
      document.setIn([...path, "name"], "");
  }
}
export function renameArgument(document: Document, path: Path, name: string) {
  if (!/^[A-Za-z_][A-Za-z0-9_]{0,63}$/.test(name))
    throw new Error(
      "Use an argument identifier of up to 64 letters, numbers or underscores, beginning with a letter or underscore.",
    );
  const old = path.at(-1),
    map = document.getIn(path.slice(0, -1), true);
  if (!isMap(map)) throw new Error("Arguments must be a mapping.");
  if (name === old) return;
  if (map.has(name)) throw new Error(`Argument ${name} already exists.`);
  const pair = map.items.find(
    (pair) => isScalar(pair.key) && pair.key.value === old,
  );
  if (pair && isScalar(pair.key)) pair.key.value = name;
}
