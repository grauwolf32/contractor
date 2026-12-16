import { useState } from "react";
import Markdown from "react-markdown";
import { Link } from "react-router";
import { AssistantMark } from "../../app/assistant-mark";
import { Icon } from "../../app/icon";
import {
  maxTurns,
  prompts,
  type Turn,
} from "../../modules/assistant/conversation";
import { ToolResults } from "./tools";
import { ActivityCard } from "./activity";
import { Tool } from "./controls";
import { Save } from "./pickers";
import type { ChatModel } from "./use-conversation";
export function Reply({
  model,
  turn,
  latest,
}: {
  model: ChatModel;
  turn: Turn;
  latest: boolean;
}) {
  const { chat, status, send, patch } = model;
  const [saving, setSaving] = useState(false),
    [copy, setCopy] = useState("");
  const intent = chat.projectId ? "handoff" : "compare";
  const { answer } = turn;
  const activity = turn.activity && (
    <ActivityCard data={turn.activity} projectId={chat.projectId} />
  );
  async function copyAnswer() {
    try {
      await navigator.clipboard.writeText(answer!);
      setCopy("Copied");
    } catch {
      setCopy("Copy unavailable");
    }
  }
  return (
    <article>
      <div className="bubble">
        {turn.question}
        {turn.documents?.map((d, i) => (
          <small key={i}>{d}</small>
        ))}
      </div>
      <div className="headAnswer">
        <AssistantMark />
        <b>Assistant</b>
        <Link to={"/runs/" + encodeURIComponent(turn.runId)}>
          View Run <Icon name="open" size={12} />
        </Link>
      </div>
      {answer ? (
        <>
          <div className="answer">
            <Markdown
              skipHtml
              allowedElements={[
                "p",
                "em",
                "strong",
                "ul",
                "ol",
                "li",
                "pre",
                "code",
                "blockquote",
                "br",
                "h2",
                "h3",
                "h4",
                "hr",
              ]}
              unwrapDisallowed
            >
              {answer}
            </Markdown>
          </div>
          <ToolResults turn={turn} projectId={chat.projectId} />
          {activity && turn.calls?.length ? (
            <details className="as-sent-context">
              <summary>Context sent with your question · 7 days</summary>
              {activity}
            </details>
          ) : (
            activity
          )}
          <div className="actions">
            {turn.saved ? (
              <Link className="sourceLink" to={turn.saved}>
                Open saved material
              </Link>
            ) : (
              <button className="ghost" onClick={() => setSaving(true)}>
                <Icon name="bookmark" size={15} />
                Save to Materials
              </button>
            )}
            {latest && (
              <button
                className="plain"
                disabled={
                  model.preview.blocked ||
                  model.busy ||
                  !model.allowed ||
                  !!chat.retry ||
                  chat.turns.length >= maxTurns
                }
                onClick={() => void send(prompts[intent][2], intent)}
              >
                {prompts[intent][0]}
                <Icon name="arrow-right" size={14} />
              </button>
            )}
            <span role="status">{copy}</span>
            <Tool
              icon="copy"
              title="Copy response"
              click={() => void copyAnswer()}
            />
          </div>
          {saving && (
            <Save
              text={answer}
              chat={{ ...chat, name: model.name }}
              close={() => setSaving(false)}
              saved={(path) => {
                patch({
                  turns: chat.turns.map((t) =>
                    t.runId === turn.runId ? { ...t, saved: path } : t,
                  ),
                });
                setSaving(false);
              }}
            />
          )}
        </>
      ) : (
        <p role="status" className="muted">
          {turn.status ??
            (latest
              ? (status.data?.state ?? "Waiting for response…")
              : "See Run for status")}
        </p>
      )}
    </article>
  );
}
