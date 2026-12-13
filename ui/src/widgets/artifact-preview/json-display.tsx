import type { ReactNode } from "react";
import "./json-display.css";

// Only colour validated, bounded JSON. Keep the original token spelling, including
// duplicate keys, escaped strings and integers outside JS's safe numeric range.
const token = /"(?:[^"\\]|\\.)*"|-?\d[\d.eE+-]*|true|false|null|[{}[\],:]/g;
const limit = 128 * 1024;

export function formattedJSON(source: string): string | undefined {
  if (source.length > limit || new TextEncoder().encode(source).length > limit)
    return undefined;
  try {
    JSON.parse(source);
  } catch {
    return undefined;
  }
  let output = "";
  let depth = 0;
  let previous = "";
  let budget = 8000;
  for (const [part] of source.matchAll(token)) {
    if (--budget < 0) return undefined;
    const opening = previous === "{" || previous === "[";
    const closing = part === "}" || part === "]";
    if (closing) depth--;
    if (opening !== closing || previous === ",")
      output += "\n" + "  ".repeat(depth);
    if (previous === ":") output += " ";
    output += part;
    if (part === "{" || part === "[") depth++;
    if (depth > 64 || output.length > limit) return undefined;
    previous = part;
  }
  return output;
}

// Source lines cannot split a JSON string. Render spans as inert React text.
export function jsonTokens(text: string): ReactNode[] {
  const parts: ReactNode[] = [];
  let from = 0;
  for (const match of text.matchAll(token)) {
    const value = match[0];
    const end = match.index + value.length;
    const kind = value.startsWith('"')
      ? /^\s*:/.test(text.slice(end))
        ? "json-key"
        : "json-string"
      : /^[-\d]/.test(value)
        ? "json-number"
        : value.length > 1
          ? "json-literal"
          : undefined;
    if (!kind) continue;
    if (from < match.index) parts.push(text.slice(from, match.index));
    parts.push(
      <span key={match.index} className={kind}>
        {value}
      </span>,
    );
    from = end;
  }
  parts.push(text.slice(from));
  return parts;
}

// Some saved messages and plain-text files carry JSON without a JSON media type.
export function looksLikeJSON(text: string) {
  const value = text.trimStart();
  return value.startsWith("{") || value.startsWith("[");
}

export function renderJSONText(text: string) {
  return looksLikeJSON(text) && formattedJSON(text) !== undefined
    ? jsonTokens(text)
    : text;
}
