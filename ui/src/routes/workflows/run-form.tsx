import { ModelPreview, useModelPreview } from "../projects/model-preview";
import { useSharedConfig } from "../../config/shared-config";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  type FormEvent,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { Link } from "react-router";

import type { ArtifactMetadata } from "../../api/artifacts";
import { usePublicAPI } from "../../api/context";
import { InvalidResponseError, PublicAPIError } from "../../api/error";
import { queryKeys } from "../../api/query-keys";
import {
  createProjectRun,
  createRun,
  type CreateRunRequest,
  type WorkflowResource,
} from "../../api/workflows";
import { ErrorNotice } from "../../app/error-notice";
import { useGuardedNavigate } from "../../app/page-location";
import { useRunDraftStore } from "../../run-drafts/context";
import {
  initialRunDraftState,
  type RunDraftEntry,
  type RunDraftIdentity,
  type RunDraftMemoryStore,
  type RunDraftState,
  type RunDraftSummary,
} from "../../run-drafts/memory";
import {
  artifactOptionKey,
  validateRunDraft,
} from "../../run-drafts/validation";
import { AlertDialog, Button, StatusChip } from "../../ui";
import { InputFields, ParameterFields } from "./run-form-fields";
import { useRunFormInventories } from "./run-form-inventories";
import { runDraftReadiness } from "./run-form-readiness";
import { RunMetadata, RuntimePlacement } from "./run-form-settings";
import { useRunDraftState } from "./run-form-state";
import { MCPConnections } from "./mcp-connections";
import { mcpConnectionCoverage } from "./mcp-coverage";
import "./run-drafts.css";

interface WorkflowRunFormProps {
  presentation?: "page" | "drawer";
  onSubmittingChange?: (pending: boolean) => void;
  workflow: WorkflowResource;
  projectId?: string;
  initialArtifactSelections?: Readonly<Record<string, string>>;
  initialArtifacts?: readonly ArtifactMetadata[];
  launchMaterial?: ArtifactMetadata;
}

function RepeatRunReview({
  repeat,
  error,
  onReviewed,
}: {
  repeat: NonNullable<RunDraftState["repeat"]>;
  error: string | undefined;
  onReviewed: (reviewed: boolean) => void;
}) {
  return (
    <section
      className={`run-repeat-review${repeat.reviewed ? " is-reviewed" : " needs-review"}`}
      aria-labelledby="run-repeat-review-title"
    >
      <div className="run-repeat-review-heading">
        <div>
          <p className="eyebrow">Configure another Run</p>
          <h4 id="run-repeat-review-title">Review retained request values</h4>
        </div>
        <Link to={`/runs/${encodeURIComponent(repeat.sourceRunId)}`}>
          Source Run
        </Link>
      </div>
      <p>
        This draft creates a new Run after you submit it. It does not retry an
        attempt, mutate the source Run or promise identical placement.
      </p>
      {repeat.notices.length === 0 ? (
        <p className="compact-empty">
          Source revisions and settings were retained.
        </p>
      ) : (
        <ul className="run-repeat-notices">
          {repeat.notices.map((notice, index) => (
            <li
              className="run-repeat-notice"
              data-severity={notice.severity}
              key={`${notice.code}:${notice.field ?? "none"}:${index}`}
            >
              <span>{notice.severity}</span>
              <div>
                <code>{notice.code}</code>
                <p>{notice.message}</p>
                {notice.field === undefined ? null : (
                  <small>Retained field: {notice.field}</small>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
      <label className="run-repeat-confirmation">
        <input
          type="checkbox"
          checked={repeat.reviewed}
          onChange={(event) => onReviewed(event.target.checked)}
        />
        I reviewed the retained inputs, labels and execution settings for this
        new Run.
      </label>
      {error === undefined ? null : (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}

function draftScopeLabel(draft: RunDraftSummary): string {
  return draft.projectId === undefined
    ? "your library"
    : `Project ${draft.projectId}`;
}

function RunDraftCapacity({
  drafts,
  onDiscard,
}: {
  drafts: RunDraftSummary[];
  onDiscard: (key: string) => void;
}) {
  return (
    <section className="run-draft-capacity" role="alert">
      <div>
        <strong>The in-memory Run draft limit is reached.</strong>
        <p>
          Choose one retained draft to discard. Contractor will not evict
          unsaved input automatically.
        </p>
      </div>
      <ul className="run-draft-capacity-list">
        {drafts.map((draft) => (
          <li key={draft.key}>
            <span>
              <code>
                {draft.workflowName}@{draft.workflowVersion}
              </code>
              <small>
                {draftScopeLabel(draft)}
                {draft.ambiguousSubmission
                  ? " · submission outcome unknown"
                  : ""}
              </small>
            </span>
            <Button
              variant="danger"
              size="sm"
              onClick={() => onDiscard(draft.key)}
            >
              Discard this draft
            </Button>
          </li>
        ))}
      </ul>
    </section>
  );
}

function WorkflowRunDraftBoundary(props: WorkflowRunFormProps) {
  const store = useRunDraftStore();
  const identity: RunDraftIdentity = {
    workflowName: props.workflow.ref.name,
    workflowVersion: props.workflow.ref.version,
    ...(props.projectId === undefined ? {} : { projectId: props.projectId }),
  };
  const initialState = initialRunDraftState(
    props.initialArtifactSelections,
    Object.fromEntries(
      Object.entries(props.initialArtifactSelections ?? {}).map(
        ([slot, selected]) => [
          slot,
          (props.initialArtifacts ?? []).filter(
            (metadata) => artifactOptionKey(metadata.artifact) === selected,
          ),
        ],
      ),
    ),
  );
  const [acquisition, setAcquisition] = useState(() =>
    store.acquire(identity, initialState),
  );

  function discardAtCapacity(key: string): void {
    store.discard(key);
    setAcquisition(store.acquire(identity, initialState));
  }

  if (acquisition.kind === "capacity") {
    return (
      <RunDraftCapacity
        drafts={acquisition.drafts}
        onDiscard={discardAtCapacity}
      />
    );
  }
  const entry = acquisition.entry;

  function discardCurrent(): void {
    store.discard(entry);
    setAcquisition(store.acquire(identity, initialState));
  }

  return (
    <WorkflowRunFormBody
      {...props}
      key={`${entry.key}:${entry.generation}`}
      draftEntry={entry}
      draftStore={store}
      onDiscardDraft={discardCurrent}
    />
  );
}

/**
 * The Run form of one exact Workflow version, standalone or in a Project.
 * Its draft lives in the tab's draft store, so closing the sheet keeps it;
 * a submission reuses one idempotency key while the request is unchanged.
 */
export function WorkflowRunForm(props: WorkflowRunFormProps) {
  const key = `${props.projectId ?? "standalone"}\u0000${props.workflow.ref.name}\u0000${props.workflow.ref.version}`;
  return <WorkflowRunDraftBoundary {...props} key={key} />;
}

function WorkflowRunFormBody({
  presentation = "page",
  launchMaterial,
  initialArtifactSelections,
  onSubmittingChange,
  workflow,
  projectId,
  draftEntry,
  draftStore,
  onDiscardDraft,
}: WorkflowRunFormProps & {
  draftEntry: RunDraftEntry;
  draftStore: RunDraftMemoryStore;
  onDiscardDraft: () => void;
}) {
  const { limits } = useSharedConfig();
  const api = usePublicAPI();
  const navigate = useGuardedNavigate();
  const queryClient = useQueryClient();
  const state = useRunDraftState(draftEntry, draftStore);
  const { draft, errors, setErrors, clearError, change } = state;
  const [discardRequested, setDiscardRequested] = useState(false);
  const unresolvedStoredRef = useRef(new Set<string>());
  const [unresolvedStored, setUnresolvedStored] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  function storedSelectionChanged(slot: string, unresolved: boolean): void {
    if (unresolvedStoredRef.current.has(slot) === unresolved) return;
    if (unresolved) unresolvedStoredRef.current.add(slot);
    else unresolvedStoredRef.current.delete(slot);
    setUnresolvedStored(new Set(unresolvedStoredRef.current));
  }
  const submission = useSyncExternalStore(
    draftStore.subscribe,
    () => draftEntry.submission,
  );
  const pending = submission === "pending";
  const [optionalParametersOpen, setOptionalParametersOpen] = useState(() =>
    Object.entries(workflow.parameters).some(
      ([name, slot]) => !slot.required && draft.parameters[name] !== undefined,
    ),
  );
  const [runtimeOptionsOpen, setRuntimeOptionsOpen] = useState(
    () =>
      draft.runtimeLabels.length > 0 ||
      draft.repeat?.notices.some((notice) =>
        notice.field?.startsWith("runtimeLabels"),
      ) === true,
  );
  const [metadataOptionsOpen, setMetadataOptionsOpen] = useState(
    () => draft.metadataLabels.length > 0,
  );
  const inventories = useRunFormInventories({
    projectId,
    inputs: workflow.inputs,
    knownArtifacts: draft.knownArtifacts,
    runtimeOptionsOpen,
    requireMCP: workflow.mcpRequirements.required,
  });
  const { artifactsPending } = inventories;
  const mcpBindings = [
    ...inventories.runtimeLabels,
    ...(inventories.defaultRuntimeConfig === undefined
      ? []
      : [inventories.defaultRuntimeConfig]),
  ];
  const mcpCoverage = mcpConnectionCoverage({
    required: workflow.mcpRequirements.required,
    selected: draft.runtimeLabels,
    bindings: mcpBindings,
    complete:
      !inventories.runtimeLabelInventory.isPending &&
      !inventories.runtimeLabelInventory.hasNextPage,
    failed: inventories.runtimeLabelInventory.isError,
  });
  const preview = useModelPreview(
    projectId,
    "workflow",
    workflow.ref.name + "@" + workflow.ref.version,
    submission === "review"
      ? () => draftStore.setSubmission(draftEntry, "idle")
      : undefined,
  );
  const keyring = draftEntry.keyring;
  const keyScope =
    projectId === undefined ? "standalone" : `project:${projectId}`;

  function validate() {
    return validateRunDraft(
      workflow,
      {
        runtimeLabels: draft.runtimeLabels,
        metadataLabels: draft.metadataLabels,
        parameters: draft.parameters,
        artifacts: draft.artifactSelections,
        project: projectId !== undefined,
        repeat: draft.repeat !== undefined,
        materialSets: draft.materialSets,
        artifactReviews: draft.artifactReviews,
      },
      (slot) => inventories.inputs[slot]?.artifactMap,
      limits,
    );
  }
  const currentValidation = validate();
  // Show constraint violations as the user edits, including retained drafts.
  // Keep the existing submit-time guidance for untouched required fields.
  const parameterErrors = Object.fromEntries(
    Object.keys(workflow.parameters).flatMap((name) => {
      const key = `parameter:${name}`;
      const message = currentValidation.errors[key];
      return draft.parameters[name] !== undefined && message
        ? [[key, message] as const]
        : [];
    }),
  );

  const mutation = useMutation({
    mutationFn: ({
      request,
      idempotencyKey,
    }: {
      request: CreateRunRequest;
      idempotencyKey: string;
      replay: boolean;
    }) =>
      projectId === undefined
        ? createRun(api, request, idempotencyKey)
        : createProjectRun(api, projectId, request, idempotencyKey),
    onSuccess: async (result) => {
      await queryClient.invalidateQueries({ queryKey: queryKeys.runs.all });
      if (projectId !== undefined) {
        await Promise.all([
          queryClient.invalidateQueries({
            queryKey: queryKeys.projects.runs(projectId),
          }),
          queryClient.invalidateQueries({
            queryKey: queryKeys.projects.artifacts.all(projectId),
          }),
        ]);
      }
      // Refresh confirmed server state even for an old submission, but only
      // finish this form if its draft survived the asynchronous refresh.
      if (!draftStore.isCurrent(draftEntry)) return;
      draftStore.discard(draftEntry);
      await navigate(`/runs/${encodeURIComponent(result.runId)}`);
    },
    onError: (error, { replay }) => {
      // Only a definitive stale preview ends an unresolved replay.
      if (
        projectId !== undefined &&
        error instanceof PublicAPIError &&
        error.status === 412
      ) {
        draftStore.setSubmission(draftEntry, "review");
        return;
      }
      const ambiguous =
        replay ||
        (error instanceof PublicAPIError &&
          (error.status === 0 ||
            error.status >= 500 ||
            error.retryable ||
            error instanceof InvalidResponseError));
      draftStore.setSubmission(draftEntry, ambiguous ? "ambiguous" : "idle");
    },
  });

  useEffect(() => {
    onSubmittingChange?.(pending);
  }, [pending, onSubmittingChange]);

  function submit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (
      !draftStore.isCurrent(draftEntry) ||
      draftEntry.submission === "pending" ||
      draftEntry.submission === "review" ||
      (Object.keys(workflow.inputs).length > 0 && artifactsPending) ||
      previewBlocked
    )
      return;
    if (unresolvedStoredRef.current.size > 0) {
      setErrors((current) => ({
        ...current,
        ...Object.fromEntries(
          [...unresolvedStoredRef.current].map((slot) => [
            `artifact:${slot}`,
            "Resolve the replacement metadata or explicitly choose another input before starting.",
          ]),
        ),
      }));
      return;
    }
    mutation.reset();
    if (!mcpCoverage.ready && !retryRequest) {
      setErrors((current) => ({
        ...current,
        runtimeLabels: mcpCoverage.message,
      }));
      return;
    }
    if (draft.repeat !== undefined && !draft.repeat.reviewed) {
      setErrors((current) => ({
        ...current,
        repeatReview:
          "Review and confirm the retained values before creating another Run.",
      }));
      return;
    }
    const validation = currentValidation;
    setErrors(validation.errors);
    if (validation.request === undefined) {
      // Open the disclosures that hold an invalid value.
      const errorKeys = Object.keys(validation.errors);
      if (
        Object.entries(workflow.parameters).some(
          ([name, slot]) =>
            !slot.required && errorKeys.includes(`parameter:${name}`),
        )
      )
        setOptionalParametersOpen(true);
      if (errorKeys.includes("runtimeLabels")) {
        setRuntimeOptionsOpen(true);
      }
      if (
        errorKeys.some(
          (key) => key === "metadataLabels" || key.startsWith("metadataLabel:"),
        )
      ) {
        setMetadataOptionsOpen(true);
      }
      return;
    }
    const request = retryRequest ?? {
      ...validation.request,
      ...preview.precondition,
    };
    const idempotencyKey = keyring.keyFor(request, keyScope);
    draftStore.setSubmission(draftEntry, "pending");
    mutation.mutate({
      request,
      idempotencyKey,
      replay: retryRequest !== undefined,
    });
  }

  const responseLost = submission === "ambiguous";
  const retryRequest =
    responseLost && currentValidation.request
      ? keyring.retryRequest(currentValidation.request, keyScope)
      : undefined;
  const previewBlocked = !retryRequest && preview.blocked;
  const readiness = runDraftReadiness({
    workflow,
    draft,
    valid:
      currentValidation.request !== undefined && unresolvedStored.size === 0,
    artifactsPending,
    inputNoun: projectId === undefined ? "file" : "material",
    connectionProblem:
      mcpCoverage.ready || retryRequest ? undefined : mcpCoverage.message,
  });
  const parameterSlots = Object.entries(workflow.parameters);
  const requiredParameters = parameterSlots.filter(([, slot]) => slot.required);
  const optionalParameters = parameterSlots.filter(
    ([, slot]) => !slot.required,
  );

  function parameterFields(slots: typeof parameterSlots, title: string) {
    return (
      <ParameterFields
        slots={slots}
        title={title}
        parameters={draft.parameters}
        errors={{ ...errors, ...parameterErrors }}
        onChange={(name, value) => {
          change("parameters", (current) => ({ ...current, [name]: value }));
          clearError(`parameter:${name}`);
        }}
      />
    );
  }

  return (
    <form
      className="run-draft"
      id="workflow-run-form"
      onSubmit={submit}
      noValidate
    >
      {discardRequested ? (
        <AlertDialog
          className="run-draft-discard-dialog"
          eyebrow="Unsaved Run setup"
          title="Discard this Run draft?"
          closeLabel="Close discard confirmation"
          cancelLabel="Keep editing"
          confirmLabel="Discard Run draft"
          onCancel={() => setDiscardRequested(false)}
          onConfirm={onDiscardDraft}
        >
          <p>
            Parameters, input selections, labels and any ambiguous submission
            identity in this tab will be removed.
          </p>
        </AlertDialog>
      ) : null}
      {presentation === "page" ? (
        <div className="run-draft-heading">
          <div>
            <p className="eyebrow">Run setup</p>
            <h3>
              {projectId === undefined
                ? "Start Workflow Run"
                : "Start Project Workflow Run"}
            </h3>
            <p className="run-draft-intro">
              Complete the declared inputs. Optional settings keep the published
              Workflow defaults until you change them.
            </p>
            <code className="run-draft-workflow">
              {workflow.ref.name}@{workflow.ref.version}
            </code>
          </div>
          <span className="run-draft-readiness" aria-live="polite">
            <StatusChip tone={readiness.tone}>{readiness.value}</StatusChip>
            <small>{readiness.copy}</small>
          </span>
        </div>
      ) : (
        <p className="run-draft-readiness is-inline" aria-live="polite">
          <StatusChip tone={readiness.tone} size="sm">
            {readiness.value}
          </StatusChip>
          <span>{readiness.copy}</span>
        </p>
      )}

      <fieldset className="run-draft-fields" disabled={pending} inert={pending}>
        {launchMaterial &&
          Object.entries(initialArtifactSelections ?? {}).map(
            ([name, value]) =>
              value === artifactOptionKey(launchMaterial.artifact) &&
              draft.artifactSelections[name] !== value &&
              !draft.materialSets[name]?.some((m) => m.key === value) ? (
                <div key={name} className="run-draft-notice" role="status">
                  <p>This draft uses a different selection for {name}.</p>
                  <Button
                    size="sm"
                    disabled={pending || unresolvedStored.has(name)}
                    onClick={() =>
                      workflow.inputs[name]?.materialSet
                        ? state.selectMembers(
                            name,
                            [{ key: value, reviewed: false }],
                            [launchMaterial],
                          )
                        : state.selectArtifact(
                            name,
                            value,
                            launchMaterial,
                            false,
                          )
                    }
                  >
                    Use {value}
                  </Button>
                </div>
              ) : null,
          )}
        {draft.repeat === undefined ? null : (
          <RepeatRunReview
            repeat={draft.repeat}
            error={errors.repeatReview}
            onReviewed={state.setRepeatReviewed}
          />
        )}

        <InputFields
          workflow={workflow}
          presentation={presentation}
          projectId={projectId}
          draft={draft}
          errors={errors}
          inventories={inventories}
          isCurrent={() =>
            draftStore.isCurrent(draftEntry) &&
            draftEntry.submission !== "pending"
          }
          onSelect={state.selectArtifact}
          onMembers={state.selectMembers}
          unresolvedStored={unresolvedStored}
          onStoredSelectionChanged={storedSelectionChanged}
          onConfirm={state.confirmArtifact}
        />
        {requiredParameters.length > 0
          ? parameterFields(requiredParameters, "Required parameters")
          : null}
        {optionalParameters.length > 0 ? (
          <details
            className="run-draft-disclosure workflow-optional-parameters"
            open={optionalParametersOpen}
            onToggle={(event) =>
              setOptionalParametersOpen(event.currentTarget.open)
            }
          >
            <summary>
              <span className="run-draft-disclosure-title">
                <strong>Optional parameters</strong>
                <small>Keep omitted unless needed</small>
              </span>
              <span className="run-draft-disclosure-status">
                {optionalParameters.length}
              </span>
            </summary>
            {parameterFields(optionalParameters, "Optional strings")}
          </details>
        ) : null}

        <MCPConnections
          draftIdentity={draftEntry.identity}
          requirements={workflow.mcpRequirements}
          selected={draft.runtimeLabels}
          bindings={mcpBindings}
          coverage={mcpCoverage}
          onRetry={() => {
            void inventories.runtimeLabelInventory.refetch();
          }}
          onChange={(update) => {
            change("runtimeLabels", update);
            clearError("runtimeLabels");
          }}
        />

        <div className="run-draft-advanced-heading">
          <div>
            <p className="eyebrow">Optional setup</p>
            <h4>Advanced settings</h4>
          </div>
          <p>
            Keep these collapsed to use the published Workflow and Runtime
            defaults.
          </p>
        </div>

        <RuntimePlacement
          selected={draft.runtimeLabels}
          errors={errors}
          inventories={inventories}
          open={runtimeOptionsOpen}
          onOpenChange={setRuntimeOptionsOpen}
          onChange={(update) => {
            change("runtimeLabels", update);
            clearError("runtimeLabels");
          }}
        />
        <RunMetadata
          labels={draft.metadataLabels}
          labelInput={draft.metadataLabelInput}
          errors={errors}
          editor={state.metadataLabels}
          open={metadataOptionsOpen}
          onOpenChange={setMetadataOptionsOpen}
        />

        {!retryRequest && <ModelPreview preview={preview} />}
      </fieldset>
      {mutation.error === null ||
      (mutation.error instanceof PublicAPIError &&
        mutation.error.status === 412) ? null : (
        <ErrorNotice error={mutation.error} />
      )}
      {responseLost ? (
        <div className="run-draft-notice" role="alert">
          <strong>The Run may already exist.</strong>
          {retryRequest ? (
            <p>
              The draft is unchanged. “Retry same request” reuses the same
              idempotency key and cannot create a second Run for this request.
            </p>
          ) : (
            <p>
              This draft changed after the lost response. Submitting it uses a
              new key and may create another Run; restore the prior values to
              retry the ambiguous request first.
            </p>
          )}
        </div>
      ) : null}
      <div className="run-submit-row">
        <span className="run-submit-status">
          <strong>{readiness.ready ? "Ready to start" : readiness.copy}</strong>
          <small>The Run opens after the Server accepts the request.</small>
        </span>
        <div className="run-draft-actions">
          {draftEntry.meaningful ? (
            <Button
              variant="ghost"
              disabled={mutation.isPending}
              onClick={() => setDiscardRequested(true)}
            >
              Discard saved draft
            </Button>
          ) : null}
          <Button
            type="submit"
            variant="primary"
            pending={pending}
            pendingLabel={
              projectId === undefined ? "Submitting…" : "Starting Project Run…"
            }
            disabled={
              Object.keys(parameterErrors).length > 0 ||
              previewBlocked ||
              (!mcpCoverage.ready && !retryRequest) ||
              unresolvedStored.size > 0 ||
              readiness.repeatReviewPending ||
              (Object.keys(workflow.inputs).length > 0 && artifactsPending)
            }
          >
            {retryRequest
              ? "Retry same request"
              : responseLost
                ? "Start changed draft with a new key"
                : projectId === undefined
                  ? "Start Workflow Run"
                  : "Start Project Workflow Run"}
          </Button>
        </div>
      </div>
    </form>
  );
}
