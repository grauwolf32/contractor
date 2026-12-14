import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent, type ReactNode } from "react";

import { usePublicAPI } from "../../../api/context";
import {
  compatibleModelSelection,
  getModelSelection,
  MODEL_ROLES,
  replaceModelSelection,
  sameModelSelection,
  type ModelSelectionValue,
} from "../../../api/model-selection";
import { queryKeys } from "../../../api/query-keys";
import { writeConflict } from "../../../app/conflict";
import { ErrorNotice } from "../../../app/error-notice";
import { formatNumber } from "../../../app/format";
import { Icon } from "../../../app/icon";
import { QueryView } from "../../../app/query-view";
import { Button, Facts, Field, TechnicalDetails } from "../../../ui";
import { SettingSection } from "../../settings/section";

const labels = {
  planner: "Planner",
  worker: "Worker",
  summarizer: "Summarizer",
  audit_completion_worker: "Audit completion",
};

type Role = (typeof MODEL_ROLES)[number];

function inheritedChoice(role: Role) {
  return role === "summarizer" ? "Use Worker model" : "Use default";
}

function ModelPicker({
  label,
  hint,
  value,
  models,
  inherit,
  disabled,
  onChange,
}: {
  label: string;
  hint: ReactNode;
  value: string;
  models: readonly { id: string }[];
  inherit?: string;
  disabled: boolean;
  onChange: (choice: string) => void;
}) {
  return (
    <Field label={label} hint={hint} className="ops-model-choice">
      {(control) => (
        <div className="ops-model-picker">
          <select
            {...control}
            title={value || inherit}
            value={value}
            disabled={disabled}
            onChange={(event) => onChange(event.target.value)}
          >
            {inherit && <option value="">{inherit}</option>}
            {value && !models.some((model) => model.id === value) && (
              <option value={value} disabled>
                {value} (unavailable)
              </option>
            )}
            {models.map(({ id }) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </select>
          <Icon name="chevron-down" size={16} />
        </div>
      )}
    </Field>
  );
}

function modelChange(term: string, before: string, after: string) {
  return {
    term,
    value: (
      <>
        <span>{before}</span>
        {" → "}
        <strong>{after}</strong>
      </>
    ),
  };
}

export function ModelSettings() {
  const api = usePublicAPI();
  const client = useQueryClient();
  const query = useQuery({
    queryKey: queryKeys.operations.modelSelection,
    queryFn: () => getModelSelection(api),
  });
  const [edit, setEdit] = useState<{
    value: ModelSelectionValue;
    etag: string;
  }>();
  const [conflict, setConflict] = useState(false);
  const [savedETag, setSavedETag] = useState<string>();
  const mutation = useMutation({
    mutationFn: ({
      value,
      etag,
    }: {
      value: ModelSelectionValue;
      etag: string;
    }) => replaceModelSelection(api, value, etag),
    onSuccess: (saved) => {
      client.setQueryData(queryKeys.operations.modelSelection, saved);
      setEdit(undefined);
      setConflict(false);
      setSavedETag(saved.etag);
    },
    onError: (error) => {
      setSavedETag(undefined);
      if (writeConflict(error) === "stale") {
        setConflict(true);
        void query.refetch();
      }
    },
  });

  return (
    <SettingSection
      id="model-selection"
      eyebrow="Model selection"
      title="Models"
      scope="Server-wide"
    >
      <QueryView
        query={query}
        loading={<p role="status">Loading saved model choices…</p>}
      >
        {(snapshot) => {
          const selection = snapshot.resource.selection;
          const etag = snapshot.etag;
          if (
            !snapshot.resource.configured ||
            selection === undefined ||
            etag === undefined
          ) {
            return <p>No model catalog is configured for this server.</p>;
          }
          const value = edit?.value ?? selection;
          const stale = conflict || (edit !== undefined && edit.etag !== etag);
          const dirty =
            edit !== undefined && !sameModelSelection(value, selection);
          const compatible = compatibleModelSelection(
            value,
            snapshot.resource.models,
          );
          const savedModel = snapshot.resource.models.find(
            (model) => model.id === selection.defaultModel,
          );
          const previewModel = snapshot.resource.models.find(
            (model) => model.id === value.defaultModel,
          );
          const overrides = MODEL_ROLES.filter(
            (role) => value.roles[role] !== undefined,
          );
          const changes = [
            ...(value.defaultModel === selection.defaultModel
              ? []
              : [
                  modelChange(
                    "Default",
                    selection.defaultModel,
                    value.defaultModel,
                  ),
                ]),
            ...MODEL_ROLES.filter(
              (role) => value.roles[role] !== selection.roles[role],
            ).map((role) =>
              modelChange(
                labels[role],
                selection.roles[role] ?? inheritedChoice(role),
                value.roles[role] ?? inheritedChoice(role),
              ),
            ),
          ];
          const change = (next: ModelSelectionValue) => {
            setEdit({ value: next, etag: edit?.etag ?? etag });
            setSavedETag(undefined);
            mutation.reset();
          };
          const submit = (event: FormEvent<HTMLFormElement>) => {
            event.preventDefault();
            if (edit === undefined || stale || !dirty || !compatible) return;
            mutation.mutate(edit);
          };
          const reset = () => {
            setEdit(undefined);
            setConflict(false);
            setSavedETag(undefined);
            mutation.reset();
          };
          return (
            <form className="ops-setting-form ops-model-form" onSubmit={submit}>
              <ModelPicker
                label="Default model"
                models={snapshot.resource.models}
                value={value.defaultModel}
                disabled={mutation.isPending}
                onChange={(defaultModel) => change({ ...value, defaultModel })}
                hint={
                  previewModel && (
                    <span className="ops-model-capacity">
                      <span>
                        Context{" "}
                        <b>{formatNumber(previewModel.contextWindowTokens)}</b>{" "}
                        tokens
                      </span>
                      <span>
                        Max output{" "}
                        <b>{formatNumber(previewModel.maxOutputTokens)}</b>{" "}
                        tokens
                      </span>
                    </span>
                  )
                }
              />
              <TechnicalDetails
                summary="Models by role"
                description={
                  overrides.length === 0
                    ? "All use default"
                    : overrides.length + " custom"
                }
                defaultOpen={Object.keys(selection.roles).length > 0}
                className="ops-model-roles"
              >
                <div className="ops-model-role-grid">
                  {MODEL_ROLES.map((role) => {
                    const choice = value.roles[role];
                    const effective = snapshot.resource.models.find(
                      (model) => model.id === (choice ?? value.defaultModel),
                    );
                    return (
                      <ModelPicker
                        key={role}
                        label={labels[role] + " model"}
                        models={snapshot.resource.models.filter(
                          (model) => model.policies[role] !== undefined,
                        )}
                        value={choice ?? ""}
                        inherit={inheritedChoice(role)}
                        disabled={mutation.isPending}
                        onChange={(model) => {
                          const roles = { ...value.roles };
                          if (model === "") delete roles[role];
                          else roles[role] = model;
                          change({ ...value, roles });
                        }}
                        hint={
                          role === "summarizer" && choice === undefined
                            ? "Uses each Worker’s selected model and context window."
                            : effective && (
                                <>
                                  {choice === undefined && effective.id + " · "}
                                  {formatNumber(
                                    effective.contextWindowTokens,
                                  )}{" "}
                                  context tokens
                                </>
                              )
                        }
                      />
                    );
                  })}
                </div>
                {overrides.length > 0 && (
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={mutation.isPending}
                    onClick={() => change({ ...value, roles: {} })}
                  >
                    Use default for all roles
                  </Button>
                )}
              </TechnicalDetails>
              {compatible ? null : (
                <p role="alert" className="notice notice-warning">
                  The selected model cannot support every role's output budget.
                  Choose a compatible override for those roles.
                </p>
              )}
              {stale ? (
                <p role="alert" className="notice notice-warning">
                  Model settings changed on the server. Your edits are
                  preserved. Load the saved selection before saving again.
                </p>
              ) : null}
              {mutation.error === null ||
              writeConflict(mutation.error) === "stale" ? null : (
                <ErrorNotice error={mutation.error} reconcileWrite />
              )}
              {savedETag === etag ? (
                <p role="status" className="notice notice-success">
                  Model defaults saved for new executions.
                </p>
              ) : null}
              {dirty || stale || mutation.isPending ? (
                <div className="ops-model-review">
                  {dirty && !stale && (
                    <div className="ops-model-preview" role="status">
                      <strong>Unsaved changes</strong>
                      <Facts
                        layout="list"
                        size="sm"
                        aria-label="Model changes to save"
                        items={changes}
                      />
                    </div>
                  )}
                  <div className="ops-form-actions">
                    <Button
                      type="submit"
                      variant="primary"
                      disabled={!dirty || stale || !compatible}
                      pending={mutation.isPending}
                      pendingLabel="Saving…"
                    >
                      Save model defaults
                    </Button>
                    <Button
                      onClick={reset}
                      disabled={
                        mutation.isPending || (edit === undefined && !conflict)
                      }
                    >
                      {stale ? "Use saved selection" : "Discard changes"}
                    </Button>
                    {mutation.error !== null ? (
                      <Button
                        variant="ghost"
                        disabled={mutation.isPending}
                        pending={query.isFetching}
                        pendingLabel="Reloading…"
                        onClick={() => void query.refetch()}
                      >
                        Refresh from server
                      </Button>
                    ) : null}
                  </div>
                </div>
              ) : null}
              <TechnicalDetails
                summary="Saved selection and limits"
                className="ops-model-info"
              >
                <Facts
                  size="sm"
                  aria-label="Saved model selection"
                  items={[
                    { term: "Saved default", value: selection.defaultModel },
                    {
                      term: "Context window",
                      value: savedModel
                        ? formatNumber(savedModel.contextWindowTokens) +
                          " tokens"
                        : "Unavailable",
                    },
                    ...MODEL_ROLES.map((role) => ({
                      term: labels[role],
                      value: selection.roles[role],
                    })),
                  ]}
                />
                <p>
                  Existing runs, check drafts and prepared evaluations keep
                  their models. Project, run and evaluation overrides take
                  precedence.
                </p>
                <p>
                  Compactors follow their Worker or Planner. The Summarizer
                  follows each Worker unless you override it. The model sets
                  context capacity. Role budgets and summarization rules stay
                  the same.
                </p>
              </TechnicalDetails>
            </form>
          );
        }}
      </QueryView>
    </SettingSection>
  );
}
