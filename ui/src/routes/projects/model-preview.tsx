import { useQuery } from "@tanstack/react-query";
import { useEffect, useId, useState } from "react";
import { usePublicAPI } from "../../api/context";
import { PublicAPIError } from "../../api/error";
import { getProjectModelSelection } from "../../api/model-selection";
import { ErrorNotice } from "../../app/error-notice";
import { Button } from "../../ui";

// Keep one reviewed request stable across lost replies. An explicit stale
// rejection is safe to replace because it committed no work.
export function useModelPreview(
  projectId: string | undefined,
  kind: "workflow" | "auditProfile",
  selector: string | undefined,
  confirmReview?: () => void,
) {
  const api = usePublicAPI();
  const form = useId();
  const enabled = !!projectId && !!selector;
  const identity = JSON.stringify([projectId, kind, selector]);
  const [conflict, setConflict] = useState<string>();
  const stale = confirmReview !== undefined || conflict === identity;
  const query = useQuery({
    queryKey: ["project-model-preview", form, identity],
    enabled,
    staleTime: Infinity,
    gcTime: 0,
    refetchOnWindowFocus: false,
    queryFn: ({ signal }) =>
      getProjectModelSelection(
        api,
        projectId!,
        signal,
        kind === "workflow"
          ? { workflow: selector! }
          : { auditProfile: selector! },
      ),
  });
  // Refresh from the mounted form, even when a prior form received the 412.
  const { refetch } = query;
  useEffect(() => {
    if (stale) void refetch();
  }, [stale, refetch]);
  const value = query.data;
  const ready =
    !!value?.available && !query.isError && !query.isFetching && !stale;
  function rejected(error: unknown) {
    if (error instanceof PublicAPIError && error.status === 412) {
      setConflict(identity);
    }
  }
  return {
    enabled,
    query,
    stale,
    rejected,
    confirm: confirmReview ?? (() => setConflict(undefined)),
    blocked: enabled && !ready,
    precondition:
      enabled && ready && value?.digest
        ? { expectedModelSelectionDigest: value.digest }
        : {},
  };
}

function origins(values: string[]) {
  return values.map((item) => item.split(".").join(" from ")).join(", ");
}

export function ModelPreview({
  preview,
}: {
  preview: ReturnType<typeof useModelPreview>;
}) {
  const { enabled, query, stale } = preview;
  if (!enabled) return null;
  const value = query.data;
  if (query.isFetching) return <p role="status">Checking model choices…</p>;
  if (query.isError || !value?.available)
    return (
      <div className="notice notice-warning">
        {query.isError ? (
          <ErrorNotice error={query.error} />
        ) : (
          <p>The project model is unavailable. Review project settings.</p>
        )}
        <Button type="button" size="sm" onClick={() => void query.refetch()}>
          Retry model preview
        </Button>
      </div>
    );
  const profiles = Object.entries(value.profiles ?? {});
  return (
    <section aria-label="Model preview" className="notice">
      <strong>Models for this request</strong>
      {profiles.length === 0 ? (
        <p>No model required.</p>
      ) : (
        profiles.map(([id, use]) => (
          <div key={id} style={{ overflowWrap: "anywhere" }}>
            <b>{id === "*" ? "Shared model capacity" : id}</b> · shared limit{" "}
            {value.modelLimits[id]}
            {use.base.length > 0 && <div>{origins(use.base)}</div>}
            {use.alternatives.length > 0 && (
              <div>Possible continuation · {origins(use.alternatives)}</div>
            )}
          </div>
        ))
      )}
      {stale && (
        <div role="alert">
          <p>Model choices changed. Review them before continuing.</p>
          <Button type="button" size="sm" onClick={preview.confirm}>
            Confirm updated models
          </Button>
        </div>
      )}
    </section>
  );
}
