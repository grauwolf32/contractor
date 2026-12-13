import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { usePublicAPI } from "../../api/context";
import { PublicAPIError } from "../../api/error";
import { queryKeys } from "../../api/query-keys";
import {
  publishWorkflow,
  type PublishWorkflowRequest,
  type WorkflowResource,
} from "../../api/workflows";
import { useSession } from "../../auth/session";
import { ErrorNotice } from "../../app/error-notice";
import { createMutationIdempotencyKey } from "../../mutations/idempotency";
import { Button } from "../../ui";

interface Submission {
  body: PublishWorkflowRequest;
  key: string;
  generation: number;
}

/** Owns one immutable request until its outcome is definite. Draft edits stay local. */
export function WorkflowPublication({
  source,
  generation,
  disabled,
  onPublished,
}: {
  source: string;
  generation: number;
  disabled: boolean;
  onPublished: (source: string, generation: number) => void;
}) {
  const api = usePublicAPI();
  const { session } = useSession();
  const queries = useQueryClient();
  const controller = useRef<AbortController | null>(null);
  const [pending, setPending] = useState(false);
  const [uncertain, setUncertain] = useState<Submission>();
  const [error, setError] = useState<unknown>();
  const [published, setPublished] = useState<WorkflowResource>();
  const [refreshError, setRefreshError] = useState<unknown>();
  useEffect(() => () => controller.current?.abort(), []);

  async function submit(submission: Submission) {
    if (controller.current !== null) return;
    const requestController = new AbortController();
    controller.current = requestController;
    setPending(true);
    setError(undefined);
    setPublished(undefined);
    setRefreshError(undefined);
    try {
      const result = await publishWorkflow(
        api,
        submission.body,
        submission.key,
        requestController.signal,
      );
      if (requestController.signal.aborted) return;
      setUncertain(undefined);
      setPublished(result);
      onPublished(submission.body.manifestYaml, submission.generation);
      const results = await Promise.allSettled(
        [
          ["workflows"],
          ["catalog", "agent-usage"],
          ["studio", "catalog"],
          queryKeys.evals.capabilities,
        ].map((queryKey) =>
          queries.invalidateQueries({ queryKey }, { throwOnError: true }),
        ),
      );
      const failed = results.find((result) => result.status === "rejected");
      if (!requestController.signal.aborted && failed?.status === "rejected")
        setRefreshError(failed.reason);
    } catch (failure) {
      if (requestController.signal.aborted) return;
      setError(failure);
      const definite =
        failure instanceof TypeError ||
        (failure instanceof PublicAPIError &&
          failure.status >= 400 &&
          failure.status < 500);
      setUncertain(definite ? undefined : submission);
    } finally {
      if (!requestController.signal.aborted) setPending(false);
      controller.current = null;
    }
  }
  if (!session?.principal.capabilities.includes("operations")) return null;
  return (
    <div>
      <Button
        disabled={disabled || pending || uncertain !== undefined}
        pending={pending}
        pendingLabel="Publishing…"
        onClick={() =>
          void submit({
            body: { manifestYaml: source },
            key: createMutationIdempotencyKey("publish-workflow"),
            generation,
          })
        }
      >
        Publish
      </Button>
      {error === undefined ? null : <ErrorNotice error={error} />}
      {uncertain === undefined ? null : (
        <p role="status">
          Publication outcome is unknown. Retry the same submitted YAML to
          confirm it.
          <Button disabled={pending} onClick={() => void submit(uncertain)}>
            Retry publication
          </Button>
        </p>
      )}
      {published === undefined ? null : (
        <p role="status">
          Published {published.ref.name}@{published.ref.version}.{" "}
          <Link
            to={`/catalog/workflows/${encodeURIComponent(published.ref.name)}/${encodeURIComponent(published.ref.version)}`}
          >
            Open published version
          </Link>
        </p>
      )}
      {refreshError === undefined ? null : (
        <ErrorNotice
          error={refreshError}
          context="Published successfully; catalog refresh failed. Open the published version or refresh the list."
        />
      )}
    </div>
  );
}
