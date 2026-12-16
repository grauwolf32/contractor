import { useQueryClient } from "@tanstack/react-query";
import { type RefObject, useEffect, useRef, useState } from "react";
import { usePublicAPI } from "../../api/context";
import { PublicAPIError } from "../../api/error";
import { queryKeys } from "../../api/query-keys";
import { answerHumanInput, type RunStatus } from "../../api/runs";
import { formatTimestamp } from "../../app/format";
import { useSession } from "../../auth/session";
import { MutationDraftKeyring } from "../../mutations/idempotency";
import { Button, StatusGlyph } from "../../ui";
import { AnswerDeadline } from "../../app/answer-deadline";
import "./human-input.css";

type Question = NonNullable<RunStatus["humanInput"]>;
type Heading = RefObject<HTMLHeadingElement | null>;
type Phase =
  | "ready"
  | "saving"
  | "checking"
  | "uncertain"
  | "accepted"
  | "closed"
  | "denied"
  | "invalid";

function denied(error: unknown) {
  return (
    error instanceof PublicAPIError && [401, 403, 404].includes(error.status)
  );
}
function failurePhase(error: unknown): Phase {
  if (denied(error)) return "denied";
  if (error instanceof PublicAPIError) {
    if (error.status === 409) return "closed";
    if (error.status === 400 || error.status === 413) return "invalid";
  }
  return "uncertain";
}

const feedback: Partial<Record<Phase, string>> = {
  uncertain: "We couldn’t confirm delivery. Try again to send the same answer.",
  closed:
    "This question has closed or another answer was accepted. Refresh to see the latest status.",
  denied: "This question is no longer available to you.",
  invalid: "The server rejected this choice. Check the available options.",
};

function optionLabel(option: string, options: string[]) {
  const label =
    option === "markdown"
      ? "Markdown"
      : option === "json"
        ? "JSON"
        : option === "both"
          ? "Both"
          : option;
  return options.includes(label) ? option : label;
}

// The owner, Run and request key the component. Neither the submission nor
// its key enters the mutation cache, browser storage or a URL.
function AnswerForm({
  run,
  question,
  stale,
  heading,
}: {
  run: RunStatus;
  question: Question;
  stale: boolean;
  heading: Heading;
}) {
  const api = usePublicAPI();
  const cache = useQueryClient();
  const [choice, setChoice] = useState("");
  const [phase, setPhase] = useState<Phase>("ready");
  const [keys] = useState(
    () =>
      new MutationDraftKeyring<{ requestId: string; choice: string }>(
        "owner-answer",
      ),
  );
  const active = useRef<AbortController | null>(null);
  const busy = phase === "saving" || phase === "checking";
  const closed =
    phase === "closed" || phase === "accepted" || phase === "denied";
  useEffect(
    () => () => {
      active.current?.abort();
    },
    [],
  );
  async function submit() {
    if (!choice || active.current || closed || stale) return;
    const controller = new AbortController();
    active.current = controller;
    const reply = { requestId: question.requestId, choice };
    setPhase("saving");
    let outcome: Phase;
    try {
      await answerHumanInput(
        api,
        run.runId,
        reply,
        keys.keyFor(reply),
        controller.signal,
      );
      outcome = "accepted";
    } catch (error) {
      outcome = failurePhase(error);
    }
    if (controller.signal.aborted) return;
    if (
      outcome === "accepted" ||
      outcome === "closed" ||
      outcome === "denied"
    ) {
      setPhase(outcome);
      heading.current?.focus();
    } else {
      setPhase("checking");
    }
    // An event can beat the POST response. Invalidate the query instead of
    // replacing a newer snapshot with a local interpretation of the reply.
    await Promise.all([
      cache.invalidateQueries({ queryKey: queryKeys.runs.all }),
      cache.invalidateQueries({ queryKey: queryKeys.queue.all }),
      ...(run.projectId
        ? [
            cache.invalidateQueries({
              queryKey: queryKeys.projects.detail(run.projectId),
            }),
          ]
        : []),
    ]);
    if (controller.signal.aborted) return;
    active.current = null;
    setPhase(outcome);
  }
  if (closed)
    return (
      <p className="notice" role="status">
        {phase === "accepted"
          ? "Answer accepted. Updating status…"
          : feedback[phase]}
      </p>
    );
  return (
    <form
      className="runs-owner-input"
      aria-labelledby="owner-question"
      onSubmit={(event) => {
        event.preventDefault();
        void submit();
      }}
    >
      <div className="owner-input-head">
        <StatusGlyph tone="review" size={20} />
        <div>
          <h2 id="owner-question">{question.question}</h2>
          <p className="ui-caption">
            <AnswerDeadline expiresAt={question.expiresAt} full />
          </p>
        </div>
      </div>
      <div className="runs-answer-actions">
        <fieldset
          className="runs-answer-options"
          data-long={
            question.options.length > 3 ||
            question.options.some((option) => option.length > 12)
              ? ""
              : undefined
          }
          disabled={busy || stale || phase === "uncertain"}
        >
          <legend className="ui-visually-hidden">Your answer</legend>
          {question.options.map((option) => (
            <label key={option}>
              <input
                type="radio"
                name="owner-choice"
                value={option}
                checked={choice === option}
                required
                onChange={() => {
                  setChoice(option);
                  setPhase("ready");
                }}
              />
              <span>{optionLabel(option, question.options)}</span>
            </label>
          ))}
        </fieldset>
        <Button
          type="submit"
          variant="primary"
          pending={busy}
          pendingLabel={phase === "saving" ? "Sending…" : "Checking…"}
          disabled={stale || !choice}
        >
          {phase === "uncertain" ? "Retry same answer" : "Send answer"}
        </Button>
      </div>
      {feedback[phase] && (
        <p role="alert" className="notice notice-warning">
          {feedback[phase]}
        </p>
      )}
    </form>
  );
}

export function HumanInput({
  run,
  readError,
  heading,
}: {
  run: RunStatus;
  readError: Error | null;
  heading: Heading;
}) {
  const { session } = useSession();
  const previous = useRef(run.humanInput?.requestId);
  const region = useRef<HTMLDivElement>(null);
  const hadFocus = useRef(false);
  useEffect(() => {
    if (
      previous.current &&
      previous.current !== run.humanInput?.requestId &&
      hadFocus.current &&
      document.activeElement === document.body
    )
      heading.current?.focus();
    previous.current = run.humanInput?.requestId;
  }, [run.humanInput?.requestId, heading]);
  if (!session || denied(readError)) return null;
  if (run.humanInput) {
    return (
      <div
        className="owner-input-shell"
        ref={region}
        onFocusCapture={() => {
          hadFocus.current = true;
        }}
        onBlurCapture={(e) => {
          if (
            e.relatedTarget &&
            !region.current?.contains(e.relatedTarget as Node)
          )
            hadFocus.current = false;
        }}
      >
        <AnswerForm
          key={JSON.stringify([
            session.principal.userId,
            run.runId,
            run.humanInput.requestId,
          ])}
          run={run}
          question={run.humanInput}
          stale={readError !== null}
          heading={heading}
        />
      </div>
    );
  }
  if (run.inputAcceptance) {
    return (
      <div className="runs-answer-confirmation" role="status">
        <StatusGlyph tone="done" />
        <span>
          Answer accepted{" "}
          <time dateTime={run.inputAcceptance.acceptedAt}>
            {formatTimestamp(run.inputAcceptance.acceptedAt)}
          </time>
        </span>
      </div>
    );
  }
  return null;
}
