import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import type { ArtifactMetadata } from "../../api/artifacts";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { createProjectRun } from "../../api/workflows";
import { Icon } from "../../app/icon";
import { useGuardedNavigate } from "../../app/page-location";
import { checkPath } from "../../modules/checks/links";
import { MutationDraftKeyring } from "../../mutations/idempotency";
import { ModelPreview, useModelPreview } from "../projects/model-preview";
import { useLaunch } from "../checks/start/launch";
import { MaterialPicker, Modal, ProjectPicker } from "./pickers";

import type { Attachment } from "../../modules/assistant/conversation";
import { operations, type Operation } from "../../modules/assistant/operations";
export function Launch({
  projectId,
  name,
  close,
  suggestion,
  attachments,
}: {
  projectId: string;
  name: string;
  close: () => void;
  suggestion: Operation | null;
  attachments: Attachment[];
}) {
  const [project, setProject] = useState({ id: projectId, name });
  const [operation, setOperation] = useState(suggestion);
  if (!project.id)
    return (
      <Modal title="Choose a project" close={close}>
        <ProjectPicker choose={(id, name) => setProject({ id, name })} />
      </Modal>
    );
  if (!operation)
    return (
      <Modal title="Start a workflow or check" close={close}>
        <p>{project.name} · Select an action to review its inputs.</p>
        {operations.map((o) => (
          <button
            key={o.selector}
            className="as-choice"
            onClick={() => setOperation(o)}
          >
            <Icon
              name={
                o.selector === "project-discovery@2" ? "checks" : "workflow"
              }
            />
            <span>
              {o.title}
              <small>{o.detail}</small>
            </span>
          </button>
        ))}
      </Modal>
    );
  return (
    <Review
      project={project}
      operation={operation}
      attachments={attachments}
      back={() => setOperation(null)}
      close={close}
    />
  );
}
function Review({
  project,
  operation,
  attachments,
  back,
  close,
}: {
  project: { id: string; name: string };
  operation: Operation;
  attachments: Attachment[];
  back: () => void;
  close: () => void;
}) {
  const api = usePublicAPI(),
    client = useQueryClient(),
    navigate = useGuardedNavigate();
  const [keys] = useState(() => new MutationDraftKeyring("assistant-workflow"));
  const { selector, inputs, media } = operation;
  const isCheck = selector === "project-discovery@2";
  const [refs, setRefs] = useState<
    Record<string, ArtifactMetadata["artifact"]>
  >(() => {
    // Reuse only explicitly selected, compatible revisions of this Project.
    const options = attachments.filter(
      (f) =>
        f.projectId === project.id &&
        f.material &&
        media.includes(f.material.mediaType),
    );
    const selected: Record<string, ArtifactMetadata["artifact"]> = {};
    for (const [index, key] of inputs.entries()) {
      const file = options[index]?.material;
      if (file) selected[key] = file.artifact;
    }
    return selected;
  });
  const [slot, setSlot] = useState(() => inputs.find((key) => !refs[key]));
  const preview = useModelPreview(
    project.id,
    isCheck ? "auditProfile" : "workflow",
    selector,
  );
  const audit = useLaunch(
    project.id,
    project.id + "/" + selector,
    preview.rejected,
  );
  const run = useMutation({
    retry: false,
    mutationFn: () => {
      const body = {
        workflow: selector,
        artifacts: refs,
        ...preview.precondition,
      };
      return createProjectRun(api, project.id, body, keys.keyFor(body));
    },
    onError: preview.rejected,
    onSuccess: (r) => {
      void client.invalidateQueries({ queryKey: queryKeys.runs.all });
      void navigate("/runs/" + encodeURIComponent(r.runId));
    },
  });
  const locked = !!audit.pending || run.isPending;
  const failure = audit.startFailure;
  const attempted = !!(failure || audit.createError || run.error);
  function confirm() {
    if (locked || preview.blocked || !inputs.every((i) => refs[i])) return;
    if (!isCheck) {
      run.mutate();
      return;
    }
    if (failure && failure.kind !== "refused") {
      audit.retryStart();
      return;
    }
    if (audit.createError) {
      audit.retryCreate();
      return;
    }
    audit.launch("start", {
      request: {
        ...preview.precondition,
        profile: { name: "project-discovery", version: "2" },
        inputs: refs,
      },
      deadlineSeconds: 4500,
    });
  }
  return (
    <Modal title={operation.title} locked={locked} close={close}>
      <p>
        <strong>{project.name}</strong> · {selector}
      </p>
      <p>{operation.detail}</p>
      {inputs.map((key) => {
        const ref = refs[key];
        return (
          <button
            key={key}
            className="as-choice"
            aria-pressed={key === slot}
            disabled={locked || attempted}
            onClick={() => setSlot(key)}
          >
            <Icon name={ref ? "check" : "attach"} />
            <span>
              {key} · {ref ? ref.namespace + "/" + ref.name : "Choose material"}
              <small>{ref?.revision ?? media.join(", ")}</small>
            </span>
          </button>
        );
      })}
      {slot ? (
        <MaterialPicker
          key={slot}
          projectId={project.id}
          accept={(m) => media.includes(m.mediaType)}
          choose={(m) => {
            const next = { ...refs, [slot]: m.artifact };
            setRefs(next);
            setSlot(inputs.find((k) => !next[k]));
          }}
        />
      ) : (
        <>
          <ModelPreview preview={preview} />
          <p>
            Confirm the exact revisions above. The result will be added to this
            project. Model usage may incur costs.
          </p>
          {run.error && (
            <p role="alert">
              Run not confirmed. Retrying reuses the same request.
            </p>
          )}
          {audit.createError && (
            <p role="alert">
              Could not confirm check creation. {audit.createError.message}
            </p>
          )}
          {failure && (
            <p role="alert">
              Check status · {failure.kind}.{" "}
              {audit.draft && (
                <Link to={checkPath(project.id, audit.draft.auditId)}>
                  View check
                </Link>
              )}
            </p>
          )}
          {failure?.kind !== "started" && (
            <button
              className="as-submit"
              onClick={confirm}
              disabled={locked || preview.blocked}
            >
              {locked
                ? "Starting…"
                : attempted
                  ? "Retry"
                  : isCheck
                    ? "Start check"
                    : "Start workflow"}
            </button>
          )}
        </>
      )}
      {!attempted && !locked && <button onClick={back}>Change action</button>}
    </Modal>
  );
}
