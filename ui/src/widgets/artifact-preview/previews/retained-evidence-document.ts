import { validate, type Schema } from "@cfworker/json-schema";
import candidatesSchema from "../../../../../api/v1alpha1/finding-candidates.schema.json";
import { isRecord } from "../../../api/json-guards";
import { plural } from "../../../app/format";

type Severity = "low" | "medium" | "high" | "critical";
type EvidenceRow = {
  key: string;
  title: string;
  location?: string | undefined;
  severity?: Severity;
  context?: string | undefined;
  text?: string | undefined;
  literal?: string | undefined;
};
export type RetainedEvidence = {
  title: string;
  summary: string;
  rows: EvidenceRow[];
  note?: string | undefined;
};
type Candidate = {
  key: string;
  title: string;
  severity: Severity;
  rule: string;
  producer: string;
  assertion: string;
  location:
    | { url: string; method?: string }
    | {
        file: string;
        line?: number;
        range?: { start_line: number; end_line: number };
      };
};
const recordKey = new RegExp(
  candidatesSchema.properties.candidates.items.properties.key.pattern,
);
const MAX_RECORDS = candidatesSchema.properties.candidates.maxItems;
const MAX_DOCUMENT_BYTES =
  candidatesSchema.properties.evidence.properties.sizeBytes.maximum;

function fileLocation(file: string, start?: number, end?: number): string {
  if (start === undefined) return file;
  return end !== undefined && end !== start
    ? `${file}:${start}–${end}`
    : `${file}:${start}`;
}

function candidateDocument(
  value: Record<string, unknown>,
): RetainedEvidence | undefined {
  if (!validate(value, candidatesSchema as Schema, "2020-12").valid) return;
  const { candidates, skipped, complete } = value as {
    candidates: Candidate[];
    skipped: Record<string, number>;
    complete: boolean;
  };
  const reasons = Object.entries(skipped).map(
    ([reason, count]) => `${reason} (${count})`,
  );
  return {
    title: "Finding candidates",
    summary: [
      plural(candidates.length, "candidate"),
      complete ? "Complete batch" : "Partial batch",
    ].join(" · "),
    note: reasons.length ? `Skipped · ${reasons.join(", ")}` : undefined,
    rows: candidates.map(
      ({ key, title, severity, rule, producer, assertion, location }) => ({
        key,
        title,
        severity,
        context: `${producer} · ${rule}`,
        location:
          "url" in location
            ? [location.method, location.url].filter(Boolean).join(" ")
            : fileLocation(
                location.file,
                location.line ?? location.range?.start_line,
                location.range?.end_line,
              ),
        text: assertion,
      }),
    ),
  };
}

function string(value: unknown): string | undefined {
  return typeof value === "string" && value.length ? value : undefined;
}
function line(value: unknown): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0
    ? value
    : undefined;
}

function scannerDocument(
  value: Record<string, unknown>,
): RetainedEvidence | undefined {
  if (
    value.schema !== "contractor.finding.scanner-evidence.v1" ||
    !Array.isArray(value.records) ||
    value.records.length > MAX_RECORDS
  )
    return;
  const rows: EvidenceRow[] = [];
  const keys = new Set<string>();
  for (const record of value.records) {
    if (
      !isRecord(record) ||
      typeof record.key !== "string" ||
      !recordKey.test(record.key) ||
      keys.has(record.key)
    )
      return;
    keys.add(record.key);
    const file = string(record.file),
      subject = string(record.subject);
    const parameter = string(record.parameter);
    const techniques = Array.isArray(record.techniques)
      ? record.techniques.filter(
          (technique): technique is string => typeof technique === "string",
        )
      : [];
    rows.push({
      key: record.key,
      title:
        string(record.rule) ??
        (parameter ? `Parameter · ${parameter}` : `Record ${rows.length + 1}`),
      location: file
        ? fileLocation(file, line(record.startLine), line(record.endLine))
        : subject && [string(record.method), subject].filter(Boolean).join(" "),
      context: [
        string(record.producer),
        string(record.engineVersion),
        string(record.matcher),
        string(record.place),
        ...techniques,
      ]
        .filter(Boolean)
        .join(" · "),
      text:
        typeof record.matched === "boolean"
          ? record.matched
            ? "Scanner reported a match"
            : "Scanner reported no match"
          : undefined,
      literal: string(record.text),
    });
  }
  return {
    title: "Scanner evidence",
    summary: plural(rows.length, "saved record"),
    rows,
  };
}

function memoryDocument(
  value: Record<string, unknown>,
): RetainedEvidence | undefined {
  if (
    value.schemaVersion !== "contractor.memory-snapshot/v1" ||
    !string(value.namespace) ||
    !Array.isArray(value.notes) ||
    value.notes.length > 16
  )
    return;
  const rows: EvidenceRow[] = [];
  const names = new Set<string>();
  for (const note of value.notes) {
    if (
      !isRecord(note) ||
      typeof note.name !== "string" ||
      !note.name ||
      names.has(note.name) ||
      typeof note.content !== "string" ||
      typeof note.description !== "string" ||
      !Array.isArray(note.tags) ||
      note.tags.length > 3 ||
      !note.tags.every((tag) => typeof tag === "string")
    )
      return;
    names.add(note.name);
    rows.push({
      key: note.name,
      title: note.name,
      context: note.tags.join(" · "),
      text: note.description,
      literal: note.content,
    });
  }
  return {
    title: "Memory snapshot",
    summary: `${value.namespace} · ${plural(rows.length, "note")}`,
    note: "Statements from memories · not independently verified.",
    rows,
  };
}

export function readRetainedEvidence(
  kind: "candidates" | "scanner" | "memory",
  value: unknown,
  source: string,
): RetainedEvidence | undefined {
  if (
    !isRecord(value) ||
    new TextEncoder().encode(source).length > MAX_DOCUMENT_BYTES
  )
    return;
  if (kind === "candidates") return candidateDocument(value);
  if (kind === "scanner") return scannerDocument(value);
  return memoryDocument(value);
}
