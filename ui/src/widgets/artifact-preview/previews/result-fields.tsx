import { useState } from "react";
import { isRecord } from "../../../api/json-guards";
import { plural } from "../../../app/format";
import { Button } from "../../../ui";

const PAGE_SIZE = 12;
const MAX_DEPTH = 8;
type Collection = Record<string, unknown> | unknown[];

function isCollection(value: unknown): value is Collection {
  return isRecord(value) || Array.isArray(value);
}
function count(value: Collection) {
  return Array.isArray(value)
    ? plural(value.length, "item")
    : plural(Object.keys(value).length, "field");
}
function fieldLabel(key: string) {
  return key
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/_/g, " ")
    .replace(/^./, (c) => c.toUpperCase());
}

const leadingFields = [
  "summary",
  "rationale",
  "findings",
  "observed",
  "judgments",
  "analysis",
  "verifiedObservations",
  "operations",
];
function itemLabel(value: unknown, index: number): string {
  if (isRecord(value)) {
    for (const key of ["title", "name", "statement", "path", "id", "key"]) {
      const label = value[key];
      if (typeof label === "string" && label.length)
        return label.length > 100 ? label.slice(0, 100) + "…" : label;
    }
  }
  return `Item ${index + 1}`;
}

function Field({
  label,
  value,
  depth,
  initialOpen,
}: {
  initialOpen: boolean;
  label: string;
  value: unknown;
  depth: number;
}) {
  const [open, setOpen] = useState(initialOpen);
  if (!isCollection(value)) {
    return (
      <div className="output-field">
        <dt>{label}</dt>
        <dd>
          {value === null ? (
            <span className="ui-caption">null</span>
          ) : value === "" ? (
            <span className="ui-caption">Empty string</span>
          ) : typeof value === "string" && value.length > 1000 ? (
            <details>
              <summary>{value.slice(0, 120)}…</summary>
              <pre className="artifact-preview">{value}</pre>
            </details>
          ) : typeof value === "number" || typeof value === "boolean" ? (
            <span
              className={
                typeof value === "number" ? "json-number" : "json-literal"
              }
            >
              {String(value)}
            </span>
          ) : (
            String(value)
          )}
        </dd>
      </div>
    );
  }
  return (
    <div className="output-group">
      <dt>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          <span aria-hidden="true">{open ? "▾" : "▸"}</span> {label}{" "}
          <small>{count(value)}</small>
        </button>
      </dt>
      {open && (
        <dd>
          {depth >= MAX_DEPTH ? (
            <p className="ui-caption">Open Source to inspect deeper fields.</p>
          ) : (
            <ResultFields value={value} depth={depth + 1} />
          )}
        </dd>
      )}
    </div>
  );
}

/** Mount children on demand. A saved document may contain thousands of fields. */
export function ResultFields({
  value,
  depth = 0,
}: {
  value: Collection;
  depth?: number;
}) {
  const [page, setPage] = useState(0);
  let keys = Array.isArray(value) ? [] : Object.keys(value);
  if (depth === 0 && !Array.isArray(value)) {
    const lead = leadingFields.filter((key) => Object.hasOwn(value, key));
    keys = [...lead, ...keys.filter((key) => !lead.includes(key))];
  }
  const total = Array.isArray(value) ? value.length : keys.length;
  const start = page * PAGE_SIZE;
  const dataAt = (index: number) =>
    Array.isArray(value) ? value[index] : value[keys[index]!];
  const pageItems = Array.from(
    { length: Math.min(PAGE_SIZE, total - start) },
    (_, i) => dataAt(start + i),
  );
  const firstGroup = pageItems.findIndex(
    (item) =>
      isCollection(item) &&
      (Array.isArray(item) ? item.length > 0 : Object.keys(item).length > 0),
  );
  if (!total) return <p className="ui-caption">{count(value)}</p>;
  return (
    <div className="output-fields">
      <dl>
        {pageItems.map((data, i) => {
          const index = start + i;
          const key = Array.isArray(value) ? undefined : keys[index];

          return (
            <Field
              key={key ?? index}
              initialOpen={depth < 2 && i === firstGroup}
              label={
                key === undefined ? itemLabel(data, index) : fieldLabel(key)
              }
              value={data}
              depth={depth}
            />
          );
        })}
      </dl>
      {total > PAGE_SIZE && (
        <div className="ui-toolbar">
          <Button
            size="xs"
            disabled={page === 0}
            onClick={() => setPage(page - 1)}
          >
            Previous
          </Button>
          <span className="ui-caption">
            {start + 1}–{Math.min(start + PAGE_SIZE, total)} of {total}
          </span>
          <Button
            size="xs"
            disabled={start + PAGE_SIZE >= total}
            onClick={() => setPage(page + 1)}
          >
            Next
          </Button>
        </div>
      )}
    </div>
  );
}

export default function StructuredOutput({ value }: { value: Collection }) {
  return (
    <section
      className="result-preview saved-output result-fields"
      aria-label="Result fields"
    >
      <header>
        <h3>Result fields</h3>
        <span className="ui-caption">{count(value)}</span>
      </header>
      <ResultFields value={value} />
    </section>
  );
}
