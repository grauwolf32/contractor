import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import type { ProjectFindingSummary } from "../../api/audits";
import { usePublicAPI } from "../../api/context";
import { PublicAPIError } from "../../api/error";
import {
  confirmFindingDuplicates,
  reviewFindingDuplicates,
  MAX_DUPLICATE_SELECTION,
  type DuplicateGroup,
  type ConfirmDuplicates,
} from "../../api/finding-duplicates";
import { MutationDraftKeyring } from "../../mutations/idempotency";
import { Button } from "../../ui";
import "./duplicate-review.css";

export function DuplicateReview({
  projectId,
  findings,
  onRefresh,
}: {
  projectId: string;
  findings: ProjectFindingSummary[];
  onRefresh: () => void;
}) {
  const [open, setOpen] = useState(false);
  const eligible = findings.filter((item) => item.duplicateTargetId === null);
  return (
    <section className="duplicate-review" aria-label="Duplicate review">
      <Button
        size="sm"
        disabled={!open && eligible.length < 2}
        onClick={() => setOpen(!open)}
      >
        {open ? "Close duplicate review" : "Review duplicates"}
      </Button>
      {open && (
        <ReviewSelection
          key={projectId}
          projectId={projectId}
          findings={eligible}
          onRefresh={onRefresh}
        />
      )}
    </section>
  );
}

function ReviewSelection({
  projectId,
  findings,
  onRefresh,
}: {
  projectId: string;
  findings: ProjectFindingSummary[];
  onRefresh: () => void;
}) {
  const api = usePublicAPI();
  const [selected, setSelected] = useState(
    () =>
      new Set(
        findings
          .slice(0, MAX_DUPLICATE_SELECTION)
          .map((item) => item.findingId),
      ),
  );
  const chosen = findings.filter((item) => selected.has(item.findingId));
  const review = useMutation({
    mutationFn: () =>
      reviewFindingDuplicates(
        api,
        projectId,
        chosen.map(({ findingId, revision }) => ({ findingId, revision })),
      ),
  });
  return (
    <div className="duplicate-review-body">
      <p>
        {chosen.length} selected of {findings.length} loaded possible issues.
        Review up to {MAX_DUPLICATE_SELECTION} at a time.
      </p>
      <details>
        <summary>Choose possible issues</summary>
        <div className="duplicate-review-selection">
          {findings.map((item) => (
            <label key={item.findingId}>
              <input
                type="checkbox"
                checked={selected.has(item.findingId)}
                disabled={
                  review.isPending ||
                  (!selected.has(item.findingId) &&
                    chosen.length >= MAX_DUPLICATE_SELECTION)
                }
                onChange={() => {
                  const next = new Set(chosen.map((item) => item.findingId));
                  if (next.has(item.findingId)) next.delete(item.findingId);
                  else next.add(item.findingId);
                  setSelected(next);
                  review.reset();
                }}
              />
              {item.title}
            </label>
          ))}
        </div>
      </details>
      <Button
        size="sm"
        pending={review.isPending}
        disabled={chosen.length < 2}
        onClick={() => review.mutate()}
      >
        Find possible duplicates
      </Button>
      {review.error && (
        <p role="alert">
          {review.error.message}{" "}
          <Button
            size="xs"
            onClick={() => {
              review.reset();
              onRefresh();
            }}
          >
            Refresh findings
          </Button>
        </p>
      )}
      {review.data && (
        <div aria-live="polite">
          <p>
            {review.data.groups.length === 0
              ? "No candidate groups found in this selection."
              : `${review.data.groups.length} candidate groups found in ${review.data.selectedCount} selected possible issues.`}{" "}
            Matches use shared coordinates and title terms. Review the evidence
            and conditions before recording a decision.
          </p>
          {review.data.groups.map((group) => (
            <GroupReview
              key={group.members
                .map((item) => `${item.findingId}:${item.revision}`)
                .join(",")}
              projectId={projectId}
              group={group}
              findings={findings}
              onRefresh={onRefresh}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function GroupReview({
  projectId,
  group,
  findings,
  onRefresh,
}: {
  projectId: string;
  group: DuplicateGroup;
  findings: ProjectFindingSummary[];
  onRefresh: () => void;
}) {
  const api = usePublicAPI();
  const client = useQueryClient();
  const id = useId();
  const [targetId, setTargetId] = useState(group.members[0]!.findingId);
  const [included, setIncluded] = useState(
    () => new Set(group.members.map((item) => item.findingId)),
  );
  const [rationale, setRationale] = useState("");
  const [keys] = useState(
    () => new MutationDraftKeyring<ConfirmDuplicates>("finding-duplicates"),
  );
  const mutation = useMutation({
    mutationFn: ({ body, key }: { body: ConfirmDuplicates; key: string }) =>
      confirmFindingDuplicates(api, projectId, body, key),
    onSuccess: async () => {
      await Promise.all([
        client.invalidateQueries({ queryKey: ["project-findings", projectId] }),
        client.invalidateQueries({
          queryKey: ["cross-project", "findings", "owner"],
        }),
        client.invalidateQueries({ queryKey: ["audits"] }),
      ]);
      onRefresh();
    },
  });
  const stale = group.members.some((item) => {
    const current = findings.find((row) => row.findingId === item.findingId);
    return current === undefined || current.revision !== item.revision;
  });
  const conflict =
    mutation.error instanceof PublicAPIError &&
    [409, 412].includes(mutation.error.status);
  const validRationale =
    rationale.trim() !== "" &&
    new TextEncoder().encode(rationale).length <= 65536 &&
    !rationale.includes("\0");
  if (mutation.isSuccess)
    return (
      <p role="status">
        Saved {mutation.data.members.length} duplicate decisions. Each original
        observation remains available in its possible issue.
      </p>
    );
  const submit = () => {
    const target = group.members.find((item) => item.findingId === targetId)!;
    const body: ConfirmDuplicates = {
      target: { findingId: target.findingId, revision: target.revision },
      members: group.members
        .filter(
          (item) => included.has(item.findingId) && item.findingId !== targetId,
        )
        .map(({ findingId, revision }) => ({ findingId, revision })),
      rationale,
    };
    mutation.mutate({ body, key: keys.keyFor(body) });
  };
  return (
    <fieldset
      className="duplicate-review-group"
      disabled={mutation.isPending || conflict}
    >
      <legend>Possible duplicates · {group.members.length} findings</legend>
      <ul className="duplicate-review-reasons">
        {[...new Set(group.pairs.flatMap((pair) => pair.reasons))].map(
          (reason) => (
            <li key={reason}>{reason}</li>
          ),
        )}
      </ul>
      <label htmlFor={`${id}-target`}>
        Keep as the original possible issue
      </label>
      <select
        id={`${id}-target`}
        value={targetId}
        disabled={mutation.isError}
        onChange={(event) => {
          setTargetId(event.target.value);
          setIncluded(new Set([...included, event.target.value]));
        }}
      >
        {group.members.map((item) => (
          <option key={item.findingId} value={item.findingId}>
            {item.title}
          </option>
        ))}
      </select>
      {group.members.map((item) => (
        <div key={item.findingId} className="duplicate-review-member">
          <label>
            <input
              type="checkbox"
              checked={included.has(item.findingId)}
              disabled={item.findingId === targetId || mutation.isError}
              onChange={() => {
                const next = new Set(included);
                if (next.has(item.findingId)) next.delete(item.findingId);
                else next.add(item.findingId);
                setIncluded(next);
              }}
            />
            {item.title}
          </label>
          <p>
            {item.description}
            {item.truncated ? "… Excerpt truncated." : ""}
          </p>
          <Link
            target="_blank"
            rel="noreferrer"
            to={`/issues/${encodeURIComponent(projectId)}/${encodeURIComponent(item.findingId)}`}
          >
            Review evidence and history
          </Link>
        </div>
      ))}
      <label htmlFor={`${id}-rationale`}>Why are these the same problem?</label>
      <textarea
        id={`${id}-rationale`}
        value={rationale}
        disabled={mutation.isError}
        maxLength={65536}
        onChange={(event) => setRationale(event.target.value)}
      />
      {stale || conflict ? (
        <p role="alert">
          Selected findings changed. Refresh findings and run duplicate review
          again.
        </p>
      ) : null}
      {mutation.error && <p role="alert">{mutation.error.message}</p>}
      <Button
        size="sm"
        variant="primary"
        disabled={
          !validRationale ||
          included.size < 2 ||
          stale ||
          conflict ||
          mutation.error !== null
        }
        pending={mutation.isPending}
        onClick={submit}
      >
        Mark {included.size - 1} as duplicates
      </Button>
      {mutation.error && !conflict && mutation.variables && (
        <Button size="sm" onClick={() => mutation.mutate(mutation.variables!)}>
          Retry this decision
        </Button>
      )}
    </fieldset>
  );
}
