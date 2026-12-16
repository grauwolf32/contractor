import { Link } from "react-router";
import { formatUSD } from "../../app/format";
import { Icon } from "../../app/icon";
import { useLLMCost } from "../../app/llm-cost-query";
import {
  maxTurns,
  maxQuestion,
  maxFiles,
  type Turn,
  type Intent,
} from "../../modules/assistant/conversation";
import { launchIntent } from "../../modules/assistant/operations";
import { ModelPreview } from "../projects/model-preview";
import { Tool, type Show } from "./controls";
import type { ChatModel } from "./use-conversation";
function Usage({ turn }: { turn: Turn }) {
  const { data } = useLLMCost("run", turn.runId, {
    enabled: !!(turn.answer || turn.status),
  });
  return (
    <Link className="usage" to={"/runs/" + encodeURIComponent(turn.runId)}>
      <Icon name="coins" size={13} />
      {data ? (
        <>
          Last reply ·{" "}
          {data.amount === null ? "Cost unavailable" : formatUSD(data.amount)}{" "}
          {data.amount === null
            ? ""
            : data.coverage === "complete"
              ? data.basis === "reported"
                ? ""
                : data.basis
              : data.coverage}
        </>
      ) : (
        "View Run"
      )}
    </Link>
  );
}

export function Composer({ model, show }: { model: ChatModel; show: Show }) {
  const { chat, name, busy, waiting, allowed, send, stop, status, patch } =
    model;
  const { retry, draft, files, problem } = chat;
  const last = chat.turns.at(-1);
  const locked =
    model.preview.blocked ||
    busy ||
    !!retry ||
    !allowed ||
    chat.turns.length >= maxTurns;
  function submit() {
    if (locked || !draft.trim()) return;
    if (launchIntent(draft) !== undefined) {
      show("launch");
      return;
    }
    void send(draft);
  }
  return (
    <div className="write">
      {!allowed && (
        <p role="status">
          {model.project.isPending ? (
            "Loading project…"
          ) : model.project.error ? (
            <>
              <span>Project unavailable.</span>
              <button
                className="plain"
                onClick={() => void model.project.refetch()}
              >
                Retry project
              </button>
            </>
          ) : (
            "Choose an active project to send a message."
          )}
        </p>
      )}
      {chat.turns.length >= maxTurns && (
        <p role="status">This chat is full. Start a new chat to continue.</p>
      )}
      {problem && (
        <div role="alert">
          {problem}
          {retry && (
            <>
              <button
                className="plain"
                disabled={busy}
                onClick={() =>
                  void send(
                    retry.body.parameters.question!,
                    retry.body.labels["assistant.intent"] as Intent,
                    retry,
                  )
                }
              >
                Retry message
              </button>
              <button
                className="plain"
                disabled={busy}
                onClick={() => patch({ retry: undefined, problem: undefined })}
              >
                Dismiss
              </button>
            </>
          )}
        </div>
      )}
      {status.error && waiting && (
        <p role="alert">
          Could not refresh the Run.{" "}
          <button className="plain" onClick={() => void status.refetch()}>
            Check again
          </button>
        </p>
      )}
      {chat.sending && !waiting && <p role="status">Preparing your message…</p>}
      {chat.projectId &&
        allowed &&
        !retry &&
        (model.preview.blocked ? (
          <ModelPreview preview={model.preview} />
        ) : (
          <details className="as-models">
            <summary>
              Model ·{" "}
              {Object.keys(model.preview.query.data?.profiles ?? {}).join(
                ", ",
              ) || "Configured selection"}
            </summary>
            <ModelPreview preview={model.preview} />
          </details>
        ))}
      <div className="composer">
        {files.length > 0 && (
          <div className="chips">
            {files.map((f, i) => (
              <div key={i} className="chip">
                <Icon name="docs" size={13} />
                <span title={f.material?.artifact.revision}>{f.name}</span>
                <Tool
                  title={"Remove " + f.name}
                  icon="close"
                  disabled={locked}
                  click={() =>
                    patch({ files: files.filter((_, index) => index !== i) })
                  }
                />
              </div>
            ))}
          </div>
        )}
        <textarea
          className="as-draft"
          rows={2}
          maxLength={maxQuestion}
          aria-label="Message Assistant"
          readOnly={chat.sending || !!retry}
          placeholder={
            chat.projectId
              ? "Ask about " + name + "…"
              : "Ask about your projects, reports or costs…"
          }
          value={draft}
          onChange={(e) => patch({ draft: e.target.value })}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div className="composerBar">
          <Tool
            icon="attach"
            title="Attach a file"
            disabled={locked || files.length >= maxFiles}
            click={() => show("attach")}
          />
          <Tool
            icon="mention"
            title="Add project material"
            disabled={locked || files.length >= maxFiles}
            click={() => show(chat.projectId ? "material" : "project")}
          />
          <Tool
            icon="play"
            title="Start a workflow or check"
            click={() => show("launch")}
            disabled={!allowed || busy}
          />
          <button
            className="plain assistant-tools-button"
            aria-label="Assistant tools"
            title="Assistant tools"
            onClick={() => show("tools")}
            disabled={locked}
          >
            <Icon name="tool" size={16} />
            <span>Tools</span>
          </button>
          <i />
          <button
            className="scope"
            onClick={() => show("scope")}
            aria-label="Choose project scope"
          >
            <Icon name={chat.projectId ? "projects" : "layers"} size={16} />
            <span className="truncate">{name}</span>
            <Icon name="chevron-down" size={13} />
          </button>
          <span className="grow" />
          {waiting ? (
            <Tool
              style="send"
              icon="stop"
              title="Stop response"
              disabled={chat.sending}
              click={() => void stop()}
            />
          ) : (
            <Tool
              style="send"
              icon="arrow-up"
              title="Send message"
              disabled={locked || !draft.trim()}
              click={submit}
            />
          )}
        </div>
      </div>
      <div className="under">
        {last ? (
          <Usage turn={last} />
        ) : (
          <span>Enter to send · Shift + Enter for a new line</span>
        )}
        <span>Messages and files stay in Runs</span>
      </div>
    </div>
  );
}
