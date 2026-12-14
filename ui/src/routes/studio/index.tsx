import { OperationPicker } from "./operation-picker";
import { addOperation } from "./operations";
import type { Operation } from "../../api/operation-catalog";
import { useEffect, useId, useMemo, useState } from "react";
import { Link, useBlocker, useSearchParams } from "react-router";
import { Dialog, DialogHeader } from "../../app/dialog";
import { useDocumentTitle } from "../../app/document-title";
import { saveBlob } from "../../app/download";
import { AlertDialog, Button, Field } from "../../ui";
import { StudioCanvas } from "./canvas";
import {
  addBlock,
  at,
  KINDS,
  kindLabel,
  MAX_SOURCE_BYTES,
  patchDraft,
  readDraft,
  removeBlock,
  renameBlock,
  sourceDiff,
  starter,
  textValue,
  type BlockType,
  type Draft,
  type Path,
} from "./document";
import { buildGraph, pathID, type StudioNode } from "./graph";
import { Inspector } from "./inspector";
import { StudioLive } from "./live";
import { validateDraft } from "./validation";
import { WorkflowPublication } from "./publication";
import { useDraftCheck } from "./use-draft-check";
import "./studio.css";

interface EditorState {
  generation: number;
  draft: Draft;
  baseline: string;
  saved: string;
  buffer: string;
  past: string[];
  future: string[];
}
const initialState = (draft: Draft, generation = 0): EditorState => ({
  generation,
  draft,
  baseline: draft.source,
  saved: draft.source,
  buffer: draft.source,
  past: [],
  future: [],
});
function boundedHistory(sources: string[]): string[] {
  let bytes = 0;
  return sources
    .slice(-50)
    .reverse()
    .filter((source) => {
      bytes += source.length * 2;
      return bytes <= 8 * MAX_SOURCE_BYTES;
    })
    .reverse();
}

export function StudioRoute() {
  useDocumentTitle("Node Studio · Library");
  const [params] = useSearchParams();
  const [state, setState] = useState(() =>
    initialState(
      starter(KINDS.find((kind) => params.get("kind") === kind) ?? "Workflow"),
    ),
  );
  const { draft } = state;
  const [selected, setSelected] = useState("");
  const [mode, setMode] = useState(params.has("audit") ? "Live" : "Design");
  const [expanded, setExpanded] = useState(false);
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [pane, setPane] = useState("Graph"),
    [tab, setTab] = useState("Problems");
  const [importing, setImporting] = useState(false),
    [replacement, setReplacement] = useState<Draft>();
  const [removing, setRemoving] = useState<StudioNode>();
  const [connect, setConnect] = useState<{ path: Path; outcome: string }>();
  const [notice, setNotice] = useState("");
  const dirty = draft.source !== state.saved || state.buffer !== draft.source;
  const pendingYAML = state.buffer !== draft.source;
  const { allowed, check, validate, invalidate } = useDraftCheck(
    draft,
    state.buffer,
    state.generation,
  );
  const issue = check?.kind === "checked" ? check.verdict.issue : undefined;
  const blocker = useBlocker(dirty);
  const graph = useMemo(() => buildGraph(draft), [draft]);
  const localProblems = useMemo(() => validateDraft(draft), [draft]);
  const problems = issue
    ? [
        {
          severity: "error" as const,
          path: issue.path?.split(".") ?? [],
          message: "Server check — " + issue.message,
        },
        ...localProblems,
      ]
    : localProblems;
  const node =
    graph.nodes.find((node) => node.id === selected) ??
    graph.nodes.find((node) => node.type !== "failure");
  const errors = localProblems.filter(
    (problem) => problem.severity === "error",
  ).length;
  const warnings = localProblems.length - errors;
  useEffect(() => {
    if (!dirty) return;
    const beforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", beforeUnload);
    return () => window.removeEventListener("beforeunload", beforeUnload);
  }, [dirty]);
  useEffect(() => {
    if (!connect && !expanded) return;
    const cancel = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (connect) setConnect(undefined);
      else setExpanded(false);
    };
    window.addEventListener("keydown", cancel);
    return () => window.removeEventListener("keydown", cancel);
  }, [connect, expanded]);
  const push = (next: Draft) => {
    const checked = readDraft(next.source);
    if (checked.source === draft.source) return;
    setState((current) => ({
      ...current,
      draft: checked,
      buffer: checked.source,
      past: boundedHistory([...current.past, current.draft.source]),
      future: [],
    }));
    setNotice("");
  };
  const patch = (path: Path, value: unknown) => {
    try {
      push(patchDraft(draft, path, value));
    } catch (error) {
      setNotice(
        error instanceof Error ? error.message : "Could not edit this field.",
      );
    }
  };
  const select = (node: StudioNode, showProperties = true) => {
    setSelected(node.id);
    if (showProperties) setPane("Properties");
  };
  const add = (type: BlockType, operation?: Operation, alternative = 0) => {
    if (pendingYAML) {
      setNotice("Apply or revert the YAML edits before changing the graph.");
      return;
    }
    try {
      const next = operation
        ? addOperation(draft, operation, alternative)
        : addBlock(draft, type);
      push(next.draft);
      setSelected(pathID(next.path));
      setPane("Properties");
    } catch (error) {
      setNotice(
        error instanceof Error ? error.message : "Could not add a block.",
      );
    }
  };
  const replace = (next: Draft) => {
    if (dirty) setReplacement(next);
    else {
      setState((current) => initialState(next, current.generation + 1));
      setSelected("");
      setConnect(undefined);
      setTab("Problems");
      setMode("Design");
      setPane("Graph");
    }
  };
  const exportYAML = () => {
    try {
      const source = state.buffer;
      const exported = readDraft(source);
      const name =
        textValue(at(exported.value, ["metadata", "name"])).replace(
          /[^A-Za-z0-9_.-]/g,
          "_",
        ) || "draft";
      saveBlob(
        new Blob([source], { type: "application/yaml;charset=utf-8" }),
        `${name}.yaml`,
      );
      setState((current) => ({
        ...current,
        saved: source,
        draft: exported,
        buffer: source,
        past:
          source === current.draft.source
            ? current.past
            : boundedHistory([...current.past, current.draft.source]),
        future: source === current.draft.source ? current.future : [],
      }));
      setNotice(
        "YAML exported. Validate the complete configuration bundle before use.",
      );
    } catch (error) {
      setNotice(
        error instanceof Error ? error.message : "YAML could not be exported.",
      );
    }
  };
  const blocks: [BlockType, string][] =
    draft.kind === "Workflow"
      ? [
          ["stage", "Stage"],
          ["input", "Input"],
          ["output", "Output"],
          ["parameter", "Parameter"],
        ]
      : draft.kind === "AuditProfile"
        ? [
            ["input", "Input"],
            ["role", "Workflow"],
          ]
        : [
            ["toolset", "Toolset"],
            ["skill", "Skill"],
          ];
  const diff = sourceDiff(state.baseline, draft.source);
  return (
    <div className="studio-page" data-expanded={expanded || undefined}>
      <header className="studio-header">
        <div>
          <Link to="/catalog/workflows">Library</Link>
          <h1>Node Studio</h1>
          <p>Local YAML draft · {dirty ? "Unsaved changes" : "In memory"}</p>
        </div>
        <div className="studio-header-actions">
          <Field label={<span className="ui-visually-hidden">Definition</span>}>
            {(control) => (
              <select
                {...control}
                value={draft.kind}
                onChange={(event) =>
                  replace(starter(event.target.value as Draft["kind"]))
                }
              >
                {KINDS.map((kind) => (
                  <option key={kind} value={kind}>
                    {kindLabel(kind)}
                  </option>
                ))}
              </select>
            )}
          </Field>
          <Button onClick={() => replace(starter(draft.kind))}>
            New draft
          </Button>
          <Button onClick={() => setImporting(true)}>Import YAML</Button>
          <Button
            pending={check?.kind === "pending"}
            pendingLabel="Checking…"
            disabled={check?.kind === "pending"}
            onClick={() => {
              setConsoleOpen(true);
              setPane("Console");
              if (pendingYAML) {
                setTab("YAML");
                try {
                  const pendingProblems = validateDraft(
                    readDraft(state.buffer),
                  );
                  const pendingErrors = pendingProblems.filter(
                    (problem) => problem.severity === "error",
                  ).length;
                  setNotice(
                    `Pending YAML: ${pendingErrors} errors, ${pendingProblems.length - pendingErrors} warnings. Apply YAML to update the graph and Problems. Apply or revert edits before a Server check.`,
                  );
                } catch (error) {
                  setNotice(
                    (error instanceof Error ? error.message : "Invalid YAML.") +
                      " Apply or revert edits before a Server check.",
                  );
                }
                return;
              }
              setTab("Problems");
              if (allowed) {
                setNotice("");
                void validate();
                return;
              }
              setNotice(
                `${errors} errors, ${warnings} warnings in local checks. ${draft.kind === "Workflow" ? "Publish validates installed references on the Server." : "Bundle references require CLI validation."}`,
              );
            }}
          >
            Validate
          </Button>
          {draft.kind === "Workflow" ? (
            <WorkflowPublication
              source={draft.source}
              generation={state.generation}
              disabled={pendingYAML}
              onPublished={(source, generation) =>
                setState((current) =>
                  current.generation === generation &&
                  current.draft.source === source &&
                  current.buffer === source
                    ? { ...current, saved: source }
                    : current,
                )
              }
            />
          ) : null}
          <Button variant="primary" onClick={exportYAML}>
            Export YAML
          </Button>
        </div>
      </header>
      <div className="studio-toolbar">
        <div role="group" aria-label="Studio mode">
          {["Design", "Live"].map((value) => (
            <Button
              key={value}
              aria-pressed={mode === value}
              onClick={() => setMode(value)}
            >
              {value}
            </Button>
          ))}
        </div>
        <span className="studio-identity">
          {textValue(at(draft.value, ["metadata", "name"]))}@
          {textValue(at(draft.value, ["metadata", "version"]))}
        </span>
        <Button
          disabled={!state.past.length || pendingYAML}
          onClick={() => {
            const source = state.past.at(-1)!;
            setState((current) => ({
              ...current,
              draft: readDraft(source),
              buffer: source,
              past: current.past.slice(0, -1),
              future: [current.draft.source, ...current.future],
            }));
          }}
        >
          Undo
        </Button>
        <Button
          disabled={!state.future.length || pendingYAML}
          onClick={() => {
            const source = state.future[0]!;
            setState((current) => ({
              ...current,
              draft: readDraft(source),
              buffer: source,
              past: boundedHistory([...current.past, current.draft.source]),
              future: current.future.slice(1),
            }));
          }}
        >
          Redo
        </Button>
        <span>
          {errors} errors · {warnings} warnings (local)
        </span>
      </div>
      {check ? (
        <p className="studio-notice" role="status">
          {check.kind === "pending"
            ? "Checking this draft against the installed catalog…"
            : check.kind === "unconfirmed"
              ? check.message
              : issue
                ? `Server check failed. ${issue.path ?? "Workflow"} — ${issue.message}`
                : "Server check passed for this draft. Publish checks it again."}
        </p>
      ) : null}
      {notice ? (
        <p className="studio-notice" role="status">
          {notice}
        </p>
      ) : null}
      {mode === "Live" ? (
        <StudioLive initialAudit={params.get("audit") ?? ""} draft={draft} />
      ) : null}
      <div className="studio-design" hidden={mode === "Live"}>
        <div
          className="studio-mobile-tabs"
          role="group"
          aria-label="Studio panels"
        >
          {["Graph", "Blocks", "Properties", "Console"].map((value) => (
            <Button
              key={value}
              aria-pressed={pane === value}
              onClick={() => {
                setPane(value);
                if (value === "Console") setConsoleOpen(true);
              }}
            >
              {value}
            </Button>
          ))}
        </div>
        <div
          className="studio-workspace"
          data-pane={pane}
          data-console={consoleOpen ? "open" : "closed"}
        >
          <aside className="studio-palette">
            <h2>Blocks</h2>
            <p>Add or drag onto the canvas.</p>
            {blocks.map(([type, label]) => (
              <button
                className="studio-palette-block"
                disabled={pendingYAML}
                key={type}
                draggable={!pendingYAML}
                onDragStart={(event) =>
                  event.dataTransfer.setData(
                    "application/contractor-studio-block",
                    type,
                  )
                }
                onClick={() => add(type)}
              >
                + {label}
              </button>
            ))}
            {draft.kind === "Workflow" && (
              <OperationPicker
                disabled={pendingYAML}
                choose={(op, index) => add("stage", op, index)}
              />
            )}
            <h3>Definition</h3>
            <Field label="Name" className="studio-field">
              {(control) => (
                <input
                  {...control}
                  disabled={pendingYAML}
                  key={textValue(at(draft.value, ["metadata", "name"]))}
                  defaultValue={textValue(
                    at(draft.value, ["metadata", "name"]),
                  )}
                  onBlur={(event) => {
                    if (
                      event.target.value !==
                      at(draft.value, ["metadata", "name"])
                    )
                      patch(["metadata", "name"], event.target.value);
                  }}
                />
              )}
            </Field>
            <Field label="Version" className="studio-field">
              {(control) => (
                <input
                  {...control}
                  disabled={pendingYAML}
                  key={textValue(at(draft.value, ["metadata", "version"]))}
                  defaultValue={textValue(
                    at(draft.value, ["metadata", "version"]),
                  )}
                  onBlur={(event) => {
                    if (
                      event.target.value !==
                      at(draft.value, ["metadata", "version"])
                    )
                      patch(["metadata", "version"], event.target.value);
                  }}
                />
              )}
            </Field>
            <p>All other authored settings remain available in YAML.</p>
          </aside>
          <div className="studio-graph-panel">
            <StudioCanvas
              key={state.generation}
              graph={graph}
              expanded={expanded}
              onExpand={() => setExpanded(!expanded)}
              selected={node?.id ?? ""}
              onSelect={select}
              problems={problems}
              onAdd={add}
              connect={connect ? JSON.stringify(connect) : undefined}
              onConnect={(target) => {
                if (!connect || pendingYAML) return;
                patch([...connect.path, "on", connect.outcome], {
                  next: target.title,
                });
                setConnect(undefined);
                setNotice("Connection added. Local checks have been updated.");
              }}
            />
            {connect ? (
              <Button
                className="studio-cancel-connect"
                onClick={() => setConnect(undefined)}
              >
                Cancel connection
              </Button>
            ) : null}
          </div>
          <fieldset
            className="studio-properties-panel"
            onInputCapture={invalidate}
            disabled={pendingYAML}
          >
            <Inspector
              key={node?.id}
              draft={draft}
              node={node}
              onPatch={patch}
              onReplace={push}
              onRename={(name) => {
                if (!node) return;
                try {
                  push(renameBlock(draft, node.path, name));
                  setSelected(pathID([...node.path.slice(0, -1), name]));
                } catch (error) {
                  setNotice(
                    error instanceof Error
                      ? error.message
                      : "Could not rename this block.",
                  );
                }
              }}
              onRemove={setRemoving}
              onConnect={(outcome) => {
                if (node) setConnect({ path: node.path, outcome });
                setPane("Graph");
              }}
            />
          </fieldset>
          <section className="studio-console" aria-label="Draft console">
            <div
              className="studio-console-tabs"
              role="group"
              aria-label="Console views"
            >
              {["Problems", "YAML", "Diff"].map((value) => (
                <Button
                  key={value}
                  aria-pressed={consoleOpen && tab === value}
                  onClick={() => {
                    setTab(value);
                    setConsoleOpen(true);
                  }}
                >
                  {value}
                  {value === "Problems" ? ` (${problems.length})` : ""}
                </Button>
              ))}
              {consoleOpen && (
                <Button
                  className="studio-hide-console"
                  size="sm"
                  onClick={() => setConsoleOpen(false)}
                >
                  Hide console
                </Button>
              )}
            </div>
            {pendingYAML ? (
              <p role="status">
                YAML has unapplied changes. Apply or revert them to edit graph
                properties.
              </p>
            ) : null}
            {tab === "Problems" ? (
              <div className="studio-console-body">
                <p>
                  Local structural and graph checks.{" "}
                  {draft.kind === "Workflow"
                    ? allowed
                      ? "Validate checks this draft against the installed catalog. Publish checks it again."
                      : "Use the configuration CLI to check installed references."
                    : "Resolve installed selectors, media compatibility, instruction files and runtime capabilities with the configuration CLI before use."}
                </p>
                {problems.length ? (
                  <ul>
                    {problems.map((problem, index) => (
                      <li key={index} data-severity={problem.severity}>
                        <button
                          onClick={() => {
                            const target = graph.nodes
                              .filter((node) =>
                                node.path.every(
                                  (part, index) => problem.path[index] === part,
                                ),
                              )
                              .sort((a, b) => b.path.length - a.path.length)[0];
                            if (target) select(target);
                            else {
                              setTab("YAML");
                              setConsoleOpen(true);
                              setPane("Console");
                            }
                          }}
                        >
                          <strong>{problem.severity}</strong> ·{" "}
                          {problem.path.join(".") || "Workflow"} —{" "}
                          {problem.message}
                        </button>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p>No errors in local checks.</p>
                )}
              </div>
            ) : null}
            {tab === "YAML" ? (
              <div className="studio-console-body">
                <Field label="Authored YAML" className="studio-field">
                  {(control) => (
                    <textarea
                      {...control}
                      className="studio-source"
                      rows={12}
                      value={state.buffer}
                      spellCheck={false}
                      onChange={(event) =>
                        setState((current) => ({
                          ...current,
                          buffer: event.target.value,
                        }))
                      }
                    />
                  )}
                </Field>
                <Button
                  disabled={!pendingYAML}
                  onClick={() => {
                    try {
                      const next = readDraft(state.buffer);
                      if (next.kind !== draft.kind) {
                        setNotice(
                          "Import a different definition kind using Import YAML.",
                        );
                        return;
                      }
                      push(next);
                      setNotice("YAML applied to the graph.");
                    } catch (error) {
                      setNotice(
                        error instanceof Error
                          ? error.message
                          : "Invalid YAML.",
                      );
                    }
                  }}
                >
                  Apply YAML
                </Button>{" "}
                <Button
                  disabled={!pendingYAML}
                  onClick={() =>
                    setState((current) => ({
                      ...current,
                      buffer: current.draft.source,
                    }))
                  }
                >
                  Revert YAML edits
                </Button>
              </div>
            ) : null}
            {tab === "Diff" ? (
              <div className="studio-console-body">
                <p>
                  Changes since import or New draft.
                  {pendingYAML
                    ? " Apply YAML to include pending edits in this diff."
                    : ""}
                </p>
                {diff.length ? (
                  <pre className="studio-diff" aria-label="YAML diff">
                    {diff.slice(0, 1000).map((line, index) => (
                      <span key={index} data-change={line.kind}>
                        {line.kind === "add"
                          ? "+"
                          : line.kind === "remove"
                            ? "−"
                            : " "}{" "}
                        {line.line}
                        {"\n"}
                      </span>
                    ))}
                  </pre>
                ) : (
                  <p>No changes.</p>
                )}
                {diff.length > 1000 ? (
                  <p>
                    Showing the first 1,000 diff lines. Export YAML for the full
                    document.
                  </p>
                ) : null}
              </div>
            ) : null}
          </section>
        </div>
      </div>
      {importing ? (
        <ImportYAML
          onClose={() => setImporting(false)}
          onImport={(draft) => {
            setImporting(false);
            replace(draft);
          }}
        />
      ) : null}
      {replacement || removing || blocker.state === "blocked" ? (
        <AlertDialog
          title={
            removing
              ? `Remove ${removing.title}?`
              : "Discard current draft changes?"
          }
          confirmLabel={
            removing ? "Remove block" : "Discard changes and continue"
          }
          cancelLabel="Keep editing"
          details={
            removing ? undefined : (
              <div className="ui-toolbar">
                <Button onClick={exportYAML}>Export YAML</Button>
              </div>
            )
          }
          onCancel={() => {
            setReplacement(undefined);
            setRemoving(undefined);
            if (blocker.state === "blocked") blocker.reset();
          }}
          onConfirm={() => {
            if (removing) {
              try {
                push(removeBlock(draft, removing.path));
                if (
                  node &&
                  removing.path.length <= node.path.length &&
                  removing.path.every(
                    (part, index) => node.path[index] === part,
                  )
                )
                  setSelected("");
              } catch (error) {
                setNotice(
                  error instanceof Error
                    ? error.message
                    : "Could not remove this block.",
                );
              }
              setRemoving(undefined);
            } else if (replacement) {
              setState((current) =>
                initialState(replacement, current.generation + 1),
              );
              setSelected("");
              setConnect(undefined);
              setReplacement(undefined);
              setMode("Design");
              setTab("Problems");
              setPane("Graph");
            } else if (blocker.state === "blocked") blocker.proceed();
          }}
        >
          <p>
            {removing
              ? "References to this block will remain and appear in Problems. You can undo the removal."
              : "This draft lives only in this tab. Export YAML to keep it before continuing."}
          </p>
        </AlertDialog>
      ) : null}
    </div>
  );
}

function ImportYAML({
  onImport,
  onClose,
}: {
  onImport: (draft: Draft) => void;
  onClose: () => void;
}) {
  const id = useId(),
    [source, setSource] = useState(""),
    [reading, setReading] = useState(false),
    [error, setError] = useState(""),
    [discard, setDiscard] = useState(false);
  const close = () => (source ? setDiscard(true) : onClose());
  return (
    <Dialog
      className="ui-dialog ui-panel"
      labelledBy={id}
      onRequestClose={close}
    >
      <DialogHeader
        id={id}
        title="Import authored YAML"
        close={{ label: "Close import", onClose: close }}
      />
      <p>
        Open one Workflow, AuditProfile or AgentTemplate file (up to 1 MiB), or
        paste YAML. Your draft stays in this tab; export it to keep your work.
      </p>
      <Field label="YAML file" className="studio-field">
        {(control) => (
          <input
            {...control}
            type="file"
            disabled={reading}
            accept=".yaml,.yml,text/yaml,application/yaml"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (!file) return;
              if (file.size > MAX_SOURCE_BYTES) {
                setError("YAML must be at most 1 MiB.");
                return;
              }
              setReading(true);
              void file
                .text()
                .then((value) => {
                  setSource(value);
                  setError("");
                  setDiscard(false);
                })
                .catch(() => setError("The file could not be read."))
                .finally(() => setReading(false));
            }}
          />
        )}
      </Field>
      <Field label="Paste YAML" className="studio-field">
        {(control) => (
          <textarea
            {...control}
            className="studio-source"
            rows={16}
            disabled={reading}
            value={source}
            spellCheck={false}
            onChange={(event) => {
              setSource(event.target.value);
              setError("");
              setDiscard(false);
            }}
          />
        )}
      </Field>
      {error ? <p role="alert">{error}</p> : null}
      {reading ? <p role="status">Reading YAML file…</p> : null}
      {discard ? (
        <p role="alert">
          Discard pasted YAML? <Button onClick={onClose}>Discard import</Button>
          <Button onClick={() => setDiscard(false)}>Keep importing</Button>
        </p>
      ) : null}
      <div className="ui-dialog-actions">
        <Button
          variant="primary"
          disabled={reading || !source.trim()}
          onClick={() => {
            try {
              onImport(readDraft(source));
            } catch (error) {
              setError(
                error instanceof Error ? error.message : "Invalid YAML.",
              );
            }
          }}
        >
          Load draft
        </Button>
      </div>
    </Dialog>
  );
}
