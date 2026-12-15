import type { SharedConfig } from "../../api/shared-config";
import { useSharedConfig } from "../../config/shared-config";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  type FormEvent,
  type ReactNode,
  useId,
  useMemo,
  useState,
} from "react";
import { useSearchParams } from "react-router";

import { usePublicAPI } from "../../api/context";
import { useProjectsIndex } from "../../api/cross-project";
import { queryKeys } from "../../api/query-keys";
import { dashboardPolling } from "../../app/dashboard-polling";
import {
  normalizeRunMetadataLabelSelectors,
  type RunMetadataLabelSelector,
} from "../../api/run-metadata-labels";
import {
  defaultRunScope,
  deleteRun,
  listRuns,
  TERMINAL_RUN_STATES,
  type RunPageRequest,
  type WorkflowRunState,
  type RunSummary,
} from "../../api/runs";
import { CursorControls } from "../../app/cursor-controls";
import { useURLCursorStack } from "../../app/pagination";
import { ErrorNotice } from "../../app/error-notice";
import {
  compactId,
  formatTimestamp,
  formatElapsed,
  plural,
} from "../../app/format";
import { RefreshButton } from "../../app/refresh-button";
import { RecordedTime } from "../../app/recorded-time";
import { QueryView } from "../../app/query-view";
import { Icon } from "../../app/icon";
import {
  AlertDialog,
  Button,
  EmptyState,
  Facts,
  Field,
  FilterChips,
  IconButton,
  IdChip,
} from "../../ui";
import { RunScopePicker } from "../../ui/analytics-controls";
import { isRunScope } from "./analytics-params";
import {
  DisclosureChevron,
  RunMetadataLabelChips,
  RunStateChip,
} from "./components";
import { RunListSourceContext } from "./source-context";
import { RunIdentity, RunsFilter } from "./list-parts";
import { elapsedOnPage } from "./run-state";
import { CompletedPageSummary } from "./page-summary";
import { RUN_STATE_LABELS } from "../../app/vocabulary";

const EVAL_FILTER_KEYS = ["purpose", "eval.name", "eval.id", "eval.leg"];

/** The eval filter fields: label key, form field and label. */
const EVAL_FIELDS = [
  ["eval.name", "evalName", "Eval name"],
  ["eval.id", "evalID", "Eval ID"],
  ["eval.leg", "evalLeg", "Eval leg"],
] as const;

const STATE_OPTIONS = [
  { value: "" as const, label: "All" },
  ...TERMINAL_RUN_STATES.map((state) => ({
    value: state,
    label: RUN_STATE_LABELS[state].label,
  })),
];

function decodeLabelSelectors(
  values: readonly string[],
  limits: SharedConfig["limits"],
): RunMetadataLabelSelector[] {
  return normalizeRunMetadataLabelSelectors(
    values.map((value) => {
      const separator = value.indexOf("=");
      if (separator <= 0) {
        throw new TypeError(
          "Every Run metadata label filter must use key=value.",
        );
      }
      return {
        key: value.slice(0, separator),
        value: value.slice(separator + 1),
      };
    }),
    limits,
  );
}

function safelyDecodeLabelSelectors(
  values: readonly string[],
  limits: SharedConfig["limits"],
): {
  selectors: RunMetadataLabelSelector[];
  error?: string;
} {
  try {
    return { selectors: decodeLabelSelectors(values, limits) };
  } catch (error) {
    return {
      selectors: [],
      error:
        error instanceof Error
          ? error.message
          : "Run metadata label filters are invalid.",
    };
  }
}

function selectorToken(selector: RunMetadataLabelSelector): string {
  return `${selector.key}=${selector.value}`;
}

function selectorLabel(selector: RunMetadataLabelSelector): string {
  return selector.value === ""
    ? selector.key
    : `${selector.key}:${selector.value}`;
}

/**
 * The URL parameters for a change made inside Completed. A terminal
 * `?state=` without a `view` opens Completed (S18), so the view is named
 * before a change can drop that state: pressing "All" must not switch to
 * the Queue.
 */
function completedParams(current: URLSearchParams): URLSearchParams {
  return current.has("view")
    ? new URLSearchParams(current)
    : new URLSearchParams([["view", "completed"], ...current]);
}

function firstSelectorValue(
  selectors: readonly RunMetadataLabelSelector[],
  key: string,
): string {
  return selectors.find((selector) => selector.key === key)?.value ?? "";
}

function RunLabelFilters({
  stateFilter,
  scopeFilter,
  refresh,
  choices,
  selectors,
  parseError,
  onReplace,
}: {
  stateFilter: ReactNode;
  scopeFilter: ReactNode;
  refresh: ReactNode;
  choices: readonly RunSummary[];
  selectors: readonly RunMetadataLabelSelector[];
  parseError: string | undefined;
  onReplace: (selectors: readonly RunMetadataLabelSelector[]) => void;
}) {
  const { limits } = useSharedConfig();
  const [validationError, setValidationError] = useState<string | undefined>();
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [mode, setMode] = useState<"labels" | "eval">(() =>
    selectors.some(
      (s) =>
        s.key.startsWith("eval.") ||
        (s.key === "purpose" && s.value === "eval"),
    )
      ? "eval"
      : "labels",
  );
  const drawer = useId();
  const keys = useId();
  const [typedKey, setTypedKey] = useState("");
  const suggestions = Array.from(
    new Set(choices.flatMap((run) => Object.keys(run.labels))),
  ).sort();
  const values = Array.from(
    new Set(
      choices.flatMap((run) =>
        Object.hasOwn(run.labels, typedKey) ? [run.labels[typedKey]] : [],
      ),
    ),
  ).sort();
  function addExact(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    try {
      onReplace([
        ...selectors,
        {
          key: String(data.get("labelKey") ?? ""),
          value: String(data.get("labelValue") ?? ""),
        },
      ]);
      setValidationError(undefined);
      setTypedKey("");
      form.reset();
      setFiltersOpen(false);
    } catch (error) {
      setValidationError(
        error instanceof Error ? error.message : "Label filter is invalid.",
      );
    }
  }

  function applyEval(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const next = selectors.filter(
      (selector) => !EVAL_FILTER_KEYS.includes(selector.key),
    );
    next.push({ key: "purpose", value: "eval" });
    for (const [key, field] of EVAL_FIELDS) {
      const value = String(data.get(field) ?? "");
      if (value !== "") {
        next.push({ key, value });
      }
    }
    try {
      onReplace(next);
      setFiltersOpen(false);
      setValidationError(undefined);
    } catch (error) {
      setValidationError(
        error instanceof Error ? error.message : "Eval filter is invalid.",
      );
    }
  }

  function remove(selector: RunMetadataLabelSelector): void {
    onReplace(
      selectors.filter(
        (candidate) =>
          candidate.key !== selector.key || candidate.value !== selector.value,
      ),
    );
    setValidationError(undefined);
  }

  return (
    <>
      <div className="runs-toolbar runs-completed-toolbar">
        {stateFilter}
        {scopeFilter}
        <div className="runs-filter-actions">
          <Button
            size="sm"
            aria-label="Metadata & eval filters"
            title="Metadata & eval filters"
            aria-expanded={filtersOpen}
            aria-controls={drawer}
            onClick={() => setFiltersOpen(!filtersOpen)}
          >
            <Icon name="filter" size={15} />
            <span className="runs-filter-title">Filters</span>
            {selectors.length > 0 && (
              <span
                className="runs-filter-count"
                aria-label={plural(selectors.length, "active filter")}
              >
                {selectors.length}
              </span>
            )}
            <Icon
              name={filtersOpen ? "chevron-up" : "chevron-down"}
              size={14}
            />
          </Button>
          {refresh}
        </div>
      </div>
      {parseError !== undefined && (
        <div className="runs-active-filters">
          <p className="ui-field-error" role="alert">
            {parseError}
          </p>
          <Button size="sm" onClick={() => onReplace([])}>
            Clear malformed metadata filters
          </Button>
        </div>
      )}
      {selectors.length > 0 && (
        <div
          className="runs-active-filters"
          aria-label="Applied filters"
          role="group"
        >
          {selectors.map((selector) => (
            <span className="runs-active-filter" key={selectorToken(selector)}>
              <code>
                {selector.key}
                <span> = </span>
                {selector.value === "" ? '""' : selector.value}
              </code>
              <IconButton
                size="xs"
                variant="ghost"
                label={`Remove filter ${selectorLabel(selector)}`}
                icon={<Icon name="close" />}
                onClick={() => remove(selector)}
              />
            </span>
          ))}
          <Button size="xs" variant="ghost" onClick={() => onReplace([])}>
            Clear metadata filters
          </Button>
        </div>
      )}
      <div id={drawer} className="runs-label-filters" hidden={!filtersOpen}>
        <div className="runs-filter-mode">
          <span>Filter by</span>
          <FilterChips
            label="Filter by"
            options={[
              { label: "Label", value: "labels" },
              { label: "Evaluation", value: "eval" },
            ]}
            value={mode}
            onChange={(v) => {
              setMode(v);
              setValidationError(undefined);
            }}
          />
        </div>
        <form
          className="runs-filter-form"
          hidden={mode !== "labels"}
          onSubmit={addExact}
        >
          <Field label="Label key">
            {(control) => (
              <input
                {...control}
                name="labelKey"
                type="text"
                list={keys}
                onChange={(e) => setTypedKey(e.target.value)}
                placeholder="e.g. team"
                autoComplete="off"
              />
            )}
          </Field>
          <datalist id={keys}>
            {suggestions.map((key) => (
              <option key={key} value={key} />
            ))}
          </datalist>
          <Field label="Label value">
            {(control) => (
              <input
                {...control}
                name="labelValue"
                type="text"
                list={keys + "-values"}
                placeholder="Exact value"
                autoComplete="off"
              />
            )}
          </Field>
          <datalist id={keys + "-values"}>
            {values.map((value) => (
              <option key={value} value={value} />
            ))}
          </datalist>
          <Button
            size="sm"
            variant="primary"
            type="submit"
            disabled={selectors.length >= limits.runMetadataMaxLabels}
          >
            <Icon name="plus" size={14} />
            Add filter
          </Button>
        </form>
        <form
          className="runs-filter-form"
          hidden={mode !== "eval"}
          onSubmit={applyEval}
        >
          {EVAL_FIELDS.map(([key, name, label]) => (
            <Field key={name} label={label}>
              {(control) => (
                <input
                  {...control}
                  name={name}
                  type="text"
                  autoComplete="off"
                  placeholder="Any"
                  defaultValue={firstSelectorValue(selectors, key)}
                />
              )}
            </Field>
          ))}
          <Button size="sm" variant="primary" type="submit">
            Apply eval filters
          </Button>
        </form>
        <small className="runs-filter-hint">
          {mode === "labels"
            ? "All labels must match exactly. Values can include =."
            : "Leave all fields blank to show every evaluation."}{" "}
          Filters appear in the URL. Avoid secrets.
        </small>
        {validationError && (
          <p className="ui-field-error" role="alert">
            {validationError}
          </p>
        )}
      </div>
    </>
  );
}

function contextSummary(
  { labels, projectId }: RunSummary,
  projectName: string | undefined,
): string {
  const count = Object.keys(labels).length;
  return (
    labels["eval.name"] ??
    projectName ??
    labels.purpose ??
    (count > 0
      ? plural(count, "label")
      : projectId
        ? compactId(projectId)
        : "Details")
  );
}

function CompletedRunRow({
  run,
  projectName,
  onDelete,
}: {
  run: RunSummary;
  projectName: string | undefined;
  onDelete: () => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const contextId = useId();
  return (
    <>
      <tr data-expanded={expanded ? "" : undefined}>
        <RunIdentity
          runId={run.runId}
          workflow={run.workflow}
          returnLabel="Completed"
        />
        <td className="run-list-state-cell">
          <RunStateChip state={run.state} awaitingInput={run.awaiting_input} />
        </td>
        <td className="run-list-labels-cell">
          <button
            type="button"
            className="runs-context-toggle"
            aria-label={`Context for ${run.runId}`}
            aria-expanded={expanded}
            aria-controls={contextId}
            onClick={() => setExpanded((value) => !value)}
          >
            <DisclosureChevron />
            <span>{contextSummary(run, projectName)}</span>
          </button>
        </td>
        <td className="run-list-elapsed-cell">
          <span className="runs-cell-label">Elapsed</span>
          {formatElapsed(elapsedOnPage(run))}
        </td>
        <td className="run-list-finished-cell">
          <span className="runs-cell-label">Finished</span>
          {run.finishedAt === undefined ? (
            "—"
          ) : (
            <>
              <RecordedTime value={run.finishedAt} />
              {run.state === "failed" && (
                <span className="ui-caption">
                  {" "}
                  · <RecordedTime value={run.finishedAt} display="clock" />
                </span>
              )}
            </>
          )}
        </td>
        <td className="run-list-actions-cell">
          {run.deletable === true ? (
            <IconButton
              className="runs-delete"
              size="sm"
              variant="ghost"
              label={`Delete Run ${run.runId}`}
              icon={<Icon name="delete" />}
              onClick={onDelete}
            />
          ) : null}
        </td>
      </tr>
      {expanded ? (
        <tr className="runs-context-row">
          <td colSpan={6}>
            <section
              className="runs-context-details"
              id={contextId}
              aria-label={`Context for ${run.runId}`}
            >
              <RunMetadataLabelChips
                labels={run.labels}
                empty="No metadata labels."
              />
              <Facts
                className="runs-inline-facts"
                items={[
                  {
                    term: "Run ID",
                    value: <IdChip value={run.runId} label="Run ID" />,
                  },
                  ...(run.projectId
                    ? [
                        {
                          term: "Project ID",
                          value: (
                            <IdChip value={run.projectId} label="Project ID" />
                          ),
                        },
                      ]
                    : []),
                  { term: "Created", value: formatTimestamp(run.createdAt) },
                  { term: "Updated", value: formatTimestamp(run.updatedAt) },
                ]}
              />
            </section>
          </td>
        </tr>
      ) : null}
    </>
  );
}

/**
 * Runs → Completed: terminal Runs newest first (S18), filtered by scope, state and
 * exact metadata labels, with deletion for Runs the Server marks deletable.
 * Filters and the page cursor live in the URL.
 */
export function CompletedRunsPanel() {
  const { limits } = useSharedConfig();
  const api = usePublicAPI();
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();
  const requestedState = searchParams.get("state");
  const state = TERMINAL_RUN_STATES.find(
    (candidate) => candidate === requestedState,
  ) as WorkflowRunState | undefined;
  const pages = useURLCursorStack();
  const [deleteTarget, setDeleteTarget] = useState<string | undefined>();
  const cursor = pages.cursor;
  const encodedLabelSelectors = searchParams.getAll("label");
  const decoded = safelyDecodeLabelSelectors(encodedLabelSelectors, limits);
  const requestedScope = searchParams.get("scope");
  const scope = isRunScope(requestedScope)
    ? requestedScope
    : defaultRunScope(decoded.selectors);
  const options: RunPageRequest = {
    scope,
    ...(state === undefined ? {} : { state }),
    lifecycle: "terminal",
    ...(cursor === undefined ? {} : { cursor }),
    labelSelectors: decoded.selectors,
  };
  const query = useQuery({
    queryKey: queryKeys.runs.list(options),
    queryFn: ({ signal }) => listRuns(api, options, signal),
    ...dashboardPolling(cursor, deleteTarget !== undefined),
    enabled: decoded.error === undefined,
  });
  // Observe the shell's project index without starting another fetch or poll.
  // Unavailable names fall back to compact IDs and never block the Run list.
  const { projects } = useProjectsIndex({ enabled: false });
  const projectNames = useMemo(
    () => new Map(projects.map((project) => [project.projectId, project.name])),
    [projects],
  );
  const deletion = useMutation({
    mutationFn: (runId: string) => deleteRun(api, runId),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.runs.all }),
        queryClient.invalidateQueries({ queryKey: queryKeys.projects.all }),
      ]);
      setDeleteTarget(undefined);
    },
  });

  function replaceScope(_: string, selected: string): void {
    const next = completedParams(searchParams);
    next.delete("cursor");
    next.set("scope", selected);
    // The evaluation shortcut cannot match a Project Run.
    if (
      selected === "project" &&
      defaultRunScope(decoded.selectors) === "eval"
    ) {
      for (const selector of decoded.selectors) {
        if (
          EVAL_FILTER_KEYS.includes(selector.key) &&
          (selector.key !== "purpose" || selector.value === "eval")
        )
          next.delete("label", selectorToken(selector));
      }
    }
    setSearchParams(next, { replace: true });
  }

  function replaceState(selected: WorkflowRunState | ""): void {
    const next = completedParams(searchParams);
    next.delete("cursor");
    if (selected === "") {
      next.delete("state");
    } else {
      next.set("state", selected);
    }
    setSearchParams(next, { replace: true });
  }

  function replaceLabelSelectors(
    nextSelectors: readonly RunMetadataLabelSelector[],
  ): void {
    const normalized = normalizeRunMetadataLabelSelectors(
      nextSelectors,
      limits,
    );
    const next = completedParams(searchParams);
    next.delete("cursor");
    next.delete("label");
    // Let the shortcut select Evals only while its label is applied.
    if (scope === "project" && defaultRunScope(normalized) === "eval")
      next.delete("scope");
    for (const selector of normalized) {
      next.append("label", selectorToken(selector));
    }
    setSearchParams(next, { replace: true });
  }

  return (
    <RunListSourceContext
      value={{ kind: "completed", label: "Completed", options }}
    >
      <div className="runs-view">
        {decoded.error === undefined && !query.isError && (
          <CompletedPageSummary items={query.data?.items} />
        )}
        <RunLabelFilters
          key={encodedLabelSelectors.join("\u0000")}
          selectors={decoded.selectors}
          choices={query.data?.items ?? []}
          parseError={decoded.error}
          onReplace={replaceLabelSelectors}
          scopeFilter={<RunScopePicker scope={scope} filter={replaceScope} />}
          stateFilter={
            <RunsFilter
              label="State"
              options={STATE_OPTIONS}
              value={state ?? ""}
              onChange={replaceState}
            />
          }
          refresh={
            <RefreshButton
              className="runs-icon-button"
              size="sm"
              isFetching={query.isFetching}
              disabled={decoded.error !== undefined}
              onRefresh={() => void query.refetch()}
            />
          }
        />
        <div className="runs-results">
          {decoded.error !== undefined ? (
            <EmptyState title="Clear the malformed metadata filters to load Runs." />
          ) : (
            <QueryView
              query={query}
              loading={
                <p className="ui-caption" aria-live="polite">
                  Loading completed Runs…
                </p>
              }
              isEmpty={(data) => data.items.length === 0}
              empty={
                <EmptyState title="No completed Runs match this view.">
                  {state || scope !== "project" || decoded.selectors.length ? (
                    <Button
                      size="sm"
                      onClick={() =>
                        setSearchParams(
                          { view: "completed" },
                          { replace: true },
                        )
                      }
                    >
                      Clear all filters
                    </Button>
                  ) : (
                    <p>Terminal Runs appear here after execution finishes.</p>
                  )}
                </EmptyState>
              }
            >
              {(data) => (
                <table className="runs-table" data-has-actions="">
                  <thead>
                    <tr>
                      <th scope="col">Workflow / Run</th>
                      <th scope="col">State</th>
                      <th scope="col">Context &amp; details</th>
                      <th
                        scope="col"
                        title="Creation to finish, including queue time"
                      >
                        Elapsed
                      </th>
                      <th scope="col">Finished</th>
                      <th scope="col">
                        <span className="ui-visually-hidden">Actions</span>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.items.map((run) => (
                      <CompletedRunRow
                        key={run.runId}
                        run={run}
                        projectName={
                          run.projectId
                            ? projectNames.get(run.projectId)
                            : undefined
                        }
                        onDelete={() => {
                          deletion.reset();
                          setDeleteTarget(run.runId);
                        }}
                      />
                    ))}
                  </tbody>
                </table>
              )}
            </QueryView>
          )}
        </div>
        <CursorControls
          size="sm"
          label="Run pages"
          {...pages.controls(query.data?.page)}
        />
        {deleteTarget === undefined ? null : (
          <AlertDialog
            eyebrow="Permanent action"
            title="Delete completed Run?"
            confirmLabel="Delete Run"
            pendingLabel="Deleting…"
            pending={deletion.isPending}
            error={
              deletion.error === null ? null : (
                <ErrorNotice error={deletion.error} />
              )
            }
            onCancel={() => {
              deletion.reset();
              setDeleteTarget(undefined);
            }}
            onConfirm={() => deletion.mutate(deleteTarget)}
          >
            <p>
              This permanently removes Run <code>{deleteTarget}</code>, its
              execution history, and all Run-owned Artifacts. Shared source
              Artifacts and published Project outputs are retained.
            </p>
          </AlertDialog>
        )}
      </div>
    </RunListSourceContext>
  );
}
