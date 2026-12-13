import { usePublicAPI } from "../../api/context";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";
import {
  importEvalDataset,
  type EvalCase,
  type EvalDataset,
  type EvalDatasetInput,
} from "../../api/evals";
import { schemaViolation } from "../../api/contract";
import { queryKeys } from "../../api/query-keys";
import { Icon } from "../../app/icon";
import { Button, Field } from "../../ui";
import { EvalError } from "./common";
import { DatasetCaseEditor } from "./dataset-case-editor";
import { DatasetRubrics, type DraftRubric } from "./dataset-rubrics";
import { useEvalOwner } from "./queries";
import { recoverableMutation } from "./recovery";
import {
  KeyValueValidityProvider,
  useKeyValueValidity,
} from "./key-value-validity";
import { MAX_EVAL_DOCUMENT_BYTES } from "./plan-size";
import { MAX_EVAL_CASES } from "./setup-model";
import "./datasets.css";

type Mode = "create" | "import";
const MAX_IMPORT_BYTES = 16 * 1024 * 1024;
function sizeError(body: EvalDatasetInput) {
  return new TextEncoder().encode(JSON.stringify(body)).length >
    MAX_EVAL_DOCUMENT_BYTES
    ? "Dataset exceeds the 1 MiB evaluation document limit; split it into several datasets."
    : null;
}

function draftCase(key: number): { key: number; value: EvalCase } {
  return {
    key,
    value: {
      id: "case-" + key,
      task: { kind: "analysis", objective: "", parameters: {} },
      inputs: {},
      requires: [],
      outputs: {},
    },
  };
}

export function DatasetAuthor({
  projectId,
  mode,
  embedded = false,
  onCancel,
  onSaved,
}: {
  projectId: string;
  mode: Mode;
  embedded?: boolean;
  onCancel: () => void;
  onSaved: (meta: EvalDataset) => void;
}) {
  const api = usePublicAPI(),
    cache = useQueryClient(),
    owner = useEvalOwner();
  const [name, setName] = useState("");
  const [id, setId] = useState<string | null>(null);
  const [cases, setCases] = useState(() => [draftCase(1)]);
  const serial = useRef(1);
  const [active, setActive] = useState(1);
  const [checks, setChecks] = useState<DraftRubric[]>([]);
  const [imported, setImported] = useState<EvalDatasetInput | null>(null);
  const [includePrivate, setIncludePrivate] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const fileGeneration = useRef(0);
  const editors = useRef<HTMLDivElement>(null);
  const focusObjective = useRef(false);
  const keyValues = useKeyValueValidity();
  const datasetId =
    id ??
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "")
      .slice(0, 128);
  const body =
    mode === "create"
      ? {
          datasetId,
          name: name.trim(),
          cases: cases.map((c) => c.value),
          privateChecks: checks.map((c) => c.value),
        }
      : imported && {
          ...imported,
          privateChecks: includePrivate ? (imported.privateChecks ?? []) : [],
        };
  const sizeProblem = body ? sizeError(body) : null;
  const save = useMutation({
    mutationFn: (request: EvalDatasetInput) =>
      recoverableMutation(owner, "dataset:" + projectId, request, (key) =>
        importEvalDataset(api, projectId, request, key),
      ),
    onSuccess: () =>
      cache.invalidateQueries({
        queryKey: queryKeys.evals.datasets(projectId),
      }),
  });
  useLayoutEffect(() => {
    if (focusObjective.current) {
      editors.current
        ?.querySelector<HTMLTextAreaElement>(
          "[data-case]:not([hidden]) textarea",
        )
        ?.focus();
      focusObjective.current = false;
    }
  }, [active]);
  function select(key: number) {
    focusObjective.current = true;
    setActive(key);
  }
  async function read(file?: File) {
    const generation = ++fileGeneration.current;
    setImported(null);
    setIncludePrivate(false);
    setError(null);
    save.reset();
    if (!file) return;
    try {
      if (file.size > MAX_IMPORT_BYTES)
        throw Error("Dataset source file is too large to inspect.");
      const source = JSON.parse(await file.text());
      if (generation !== fileGeneration.current) return;
      const visible = { ...source, privateChecks: [] };
      const tooLarge = sizeError(visible);
      if (tooLarge) throw Error(tooLarge);
      const issue = schemaViolation("EvalDatasetInput", visible);
      if (issue) throw Error("Invalid dataset document at " + issue + ".");
      setImported(source);
    } catch (e) {
      if (generation === fileGeneration.current)
        setError(
          e instanceof Error ? e : new Error("Cannot read the dataset."),
        );
    }
  }
  function submit() {
    if (!body || sizeProblem || save.isPending) return;
    if (mode === "create") {
      const missing = cases.find((c) => !c.value.task.objective.trim());
      if (missing) {
        select(missing.key);
        editors.current
          ?.querySelector<HTMLTextAreaElement>(
            "[data-case]:not([hidden]) textarea",
          )
          ?.focus();
        setError(new Error("Enter an objective for each case."));
        return;
      }
      if (!datasetId) {
        setError(new Error("Enter a dataset ID in Dataset settings."));
        return;
      }
    }
    const issue = schemaViolation("EvalDatasetInput", body);
    if (issue) {
      setError(new Error("Invalid dataset field at " + issue + "."));
      return;
    }
    if (new Set(body.cases.map((c) => c.id)).size !== body.cases.length) {
      setError(new Error("Each case needs a unique ID."));
      return;
    }
    setError(null);
    save.mutate(body, { onSuccess: onSaved });
  }
  const Heading = embedded ? "h2" : "h1";
  const importMode = mode === "import";
  return (
    <section className="ds-compose">
      <header className="ds-header">
        <Heading>{importMode ? "Import JSON" : "Create dataset"}</Heading>
      </header>
      <fieldset className="ds-form" disabled={save.isPending}>
        {importMode ? (
          <div className="ds-import-body">
            <Field label="Dataset document">
              {(control) => (
                <input
                  {...control}
                  type="file"
                  accept=".json,application/json"
                  onChange={(e) => void read(e.target.files?.[0])}
                />
              )}
            </Field>
            <p className="ui-caption">
              Import includes visible cases. Private rubrics are opt-in.
            </p>
            {imported && (
              <>
                {!sizeProblem && (
                  <div className="eval-import-summary">
                    <strong>{imported.name}</strong> · {imported.cases.length}{" "}
                    cases
                  </div>
                )}
                {(imported.privateChecks?.length ?? 0) > 0 && (
                  <label className="eval-checkbox">
                    <input
                      type="checkbox"
                      checked={includePrivate}
                      onChange={(e) => setIncludePrivate(e.target.checked)}
                    />
                    Include private assessment rubrics and expectations in the
                    evaluator partition
                  </label>
                )}
                {!sizeProblem && (
                  <ul>
                    {imported.cases.map((c, i) => (
                      <li key={i}>{c.id}</li>
                    ))}
                  </ul>
                )}
              </>
            )}
            <a download href="/assets/evaluation-dataset.json">
              Download example JSON
            </a>
          </div>
        ) : (
          <>
            <Field label="Dataset name">
              {(control) => (
                <input
                  {...control}
                  required
                  maxLength={256}
                  value={name}
                  placeholder="e.g. Invoice reconciliation"
                  onChange={(e) => setName(e.target.value)}
                />
              )}
            </Field>
            <div className="ds-case-tabs" aria-label="Draft cases">
              {cases.map((c, i) => (
                <Button
                  key={c.key}
                  size="sm"
                  aria-pressed={active === c.key}
                  onClick={() => select(c.key)}
                >
                  Case {i + 1}
                </Button>
              ))}
              <Button
                size="sm"
                icon={<Icon name="plus" size={14} />}
                disabled={cases.length >= MAX_EVAL_CASES}
                onClick={() => {
                  const c = draftCase(++serial.current);
                  setCases([...cases, c]);
                  select(c.key);
                }}
              >
                Add case
              </Button>
            </div>
            <KeyValueValidityProvider value={keyValues.register}>
              <div ref={editors}>
                {cases.map((c, i) => (
                  <div
                    key={c.key}
                    data-case={c.key}
                    hidden={c.key !== active}
                    className="ds-author-case"
                  >
                    <DatasetCaseEditor
                      projectId={projectId}
                      value={c.value}
                      onChange={(value) =>
                        setCases((all) =>
                          all.map((row) =>
                            row.key === c.key ? { ...row, value } : row,
                          ),
                        )
                      }
                    />
                    {cases.length > 1 && (
                      <div>
                        <Button
                          size="xs"
                          variant="ghost"
                          onClick={() => {
                            const remaining = cases.filter(
                              (row) => row.key !== c.key,
                            );
                            setCases(remaining);
                            select(
                              remaining[Math.min(i, remaining.length - 1)]!.key,
                            );
                          }}
                        >
                          Remove case {i + 1}
                        </Button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
              <div className="ds-options">
                <details className="ds-extra">
                  <summary>Dataset settings</summary>
                  <Field label="Dataset ID">
                    {(control) => (
                      <input
                        {...control}
                        value={datasetId}
                        maxLength={128}
                        onChange={(e) => setId(e.target.value)}
                      />
                    )}
                  </Field>
                </details>
                <DatasetRubrics checks={checks} onChange={setChecks} />
              </div>
            </KeyValueValidityProvider>
          </>
        )}
        <EvalError
          error={error ?? (sizeProblem ? new Error(sizeProblem) : save.error)}
        />
        <footer>
          <Button onClick={onCancel}>Cancel</Button>
          <Button
            variant="primary"
            pending={save.isPending}
            pendingLabel="Saving revision…"
            disabled={
              !body ||
              Boolean(sizeProblem) ||
              (!importMode && (!name.trim() || keyValues.invalid))
            }
            onClick={submit}
          >
            {importMode ? "Import revision" : "Save revision"}
          </Button>
        </footer>
      </fieldset>
    </section>
  );
}
