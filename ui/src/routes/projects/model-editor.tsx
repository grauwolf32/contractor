import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { usePublicAPI } from "../../api/context";
import {
  getProjectModelSelection,
  getModelSelection,
  compatibleModelSelection,
} from "../../api/model-selection";
import { updateProject, type Project } from "../../api/projects";
import { queryKeys } from "../../api/query-keys";
import { ErrorNotice } from "../../app/error-notice";
import { Button } from "../../ui";
import { useUnsavedDraft } from "./project-drafts";

const roleNames: Record<string, string> = {
  planner: "Planner",
  worker: "Worker",
  assistant: "Assistant",
  audit_completion_worker: "Check completion",
  summarizer: "Summaries",
};

export function ProjectModelEditor({
  project,
  operator,
}: {
  project: Project;
  operator: boolean;
}) {
  const api = usePublicAPI();
  const client = useQueryClient();
  const heading = useId();
  const [draft, setDraft] = useState<{
    revision: string;
    value: string;
  } | null>(null);
  const id = project.projectId;
  const detail = queryKeys.projects.detail(id);
  const query = useQuery({
    queryKey: queryKeys.projects.modelSelection(id, project.revision),
    queryFn: ({ signal }) => getProjectModelSelection(api, id, signal),
  });
  const choices = useQuery({
    queryKey: queryKeys.operations.modelSelection,
    queryFn: () => getModelSelection(api),
    enabled: operator,
  });
  const data = query.data;
  const saved = project.modelId ?? "";
  const value = draft?.value ?? saved;
  const stale =
    (draft !== null && draft.revision !== project.revision) ||
    (data !== undefined && data.projectRevision !== project.revision);
  const models =
    choices.data?.resource.models.filter((m) =>
      compatibleModelSelection({ defaultModel: m.id, roles: {} }, [m]),
    ) ?? [];
  const allowed = value === "" || models.some((m) => m.id === value);
  const save = useMutation({
    mutationFn: (edit: { revision: string; value: string }) =>
      updateProject(api, {
        projectId: id,
        expectedRevision: edit.revision,
        request: { modelId: edit.value || null },
      }),
    onSuccess: (updated) => {
      client.setQueryData(detail, updated);
      void client.invalidateQueries({
        queryKey: queryKeys.projects.lists(project.kind),
      });
      setDraft(null);
    },
  });
  useUnsavedDraft(draft !== null);
  function reload() {
    save.reset();
    setDraft(null);
    void client.invalidateQueries({ queryKey: detail });
    if (operator)
      void client.invalidateQueries({
        queryKey: queryKeys.operations.modelSelection,
      });
  }
  return (
    <section className="projects-panel" aria-labelledby={heading}>
      <div className="projects-section-heading">
        <h3 id={heading}>Model</h3>
      </div>
      <div className="projects-editor">
        {query.isPending ? <p role="status">Loading model settings…</p> : null}
        {query.error ? (
          <ErrorNotice
            error={query.error}
            onRetry={() => void query.refetch()}
          />
        ) : null}
        {data && data.projectRevision === project.revision ? (
          <>
            {!data.available ? (
              <p role="alert">
                The saved model {data.modelId} is unavailable. Choose a deployed
                model or restore server settings before starting a check that
                needs it.
              </p>
            ) : data.source === "workflow" ? (
              <p>Workflows choose their own models.</p>
            ) : (
              <p>
                {data.source === "server" ? "Server default" : "Project model"}{" "}
                · <strong>{data.selection?.defaultModel}</strong>
              </p>
            )}
            {Object.entries(data.selection?.roles ?? {}).map(
              ([role, model]) => (
                <p key={role}>
                  {roleNames[role]} · {model}
                </p>
              ),
            )}
            {Object.entries(data.modelLimits).map(([model, limit]) => (
              <p className="ui-caption" key={model}>
                {model === "*" ? "All models" : model} · {limit} concurrent{" "}
                {limit === 1 ? "step" : "steps"} across all projects
              </p>
            ))}
            <p className="ui-caption">
              Applies to new runs, check drafts and Assistant messages. A
              project model overrides server role choices. Individual steps can
              specify their own model. Existing runs and checks keep their
              selection.
            </p>
          </>
        ) : null}
        {operator && choices.error ? (
          <ErrorNotice
            error={choices.error}
            onRetry={() => void choices.refetch()}
          />
        ) : null}
        {operator && (models.length > 0 || saved || draft) ? (
          <form
            className="projects-form"
            onSubmit={(event) => {
              event.preventDefault();
              if (draft && allowed && !stale && !save.isPending)
                save.mutate(draft);
            }}
          >
            <label className="projects-field">
              <span>Model for new runs and checks</span>
              <select
                value={value}
                disabled={save.isPending}
                onChange={(event) => {
                  save.reset();
                  const next = event.target.value;
                  setDraft(
                    next === saved
                      ? null
                      : {
                          value: next,
                          revision: draft?.revision ?? project.revision,
                        },
                  );
                }}
              >
                <option value="">Use server settings</option>
                {!allowed ? (
                  <option disabled value={value}>
                    {value} (unavailable)
                  </option>
                ) : null}
                {models.map((m) => (
                  <option value={m.id} key={m.id}>
                    {m.id}
                  </option>
                ))}
              </select>
            </label>
            {draft ? (
              <div className="ui-toolbar">
                <Button
                  type="submit"
                  disabled={!allowed || stale || save.isPending}
                >
                  {save.isPending ? "Saving…" : "Save model"}
                </Button>
                <Button
                  type="button"
                  disabled={save.isPending}
                  onClick={reload}
                >
                  Discard and reload
                </Button>
              </div>
            ) : null}
          </form>
        ) : null}
        {stale ? (
          <p role="alert">
            Project settings changed. Reload to review the saved choice.
          </p>
        ) : null}
        {stale && !draft ? (
          <Button onClick={reload}>Reload project</Button>
        ) : null}
        {save.error ? <ErrorNotice error={save.error} reconcileWrite /> : null}
        {save.isSuccess && data?.projectRevision === project.revision ? (
          <p role="status">Model settings saved.</p>
        ) : null}
      </div>
    </section>
  );
}
