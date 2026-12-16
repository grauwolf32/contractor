import {
  isTerminalRunState,
  listRuns,
  type RunStatus,
  type RunSummary,
} from "../../api/runs";
import type { PublicAPI } from "../../api/client";
import type { ArtifactMetadata } from "../../api/artifacts";
import {
  assistantWorkflow,
  hasToolResults,
  parseReply,
  type ToolCall,
} from "./tools";
import type { Activity } from "./activity";
import { createMutationIdempotencyKey } from "../../mutations/idempotency";

export const maxTurns = 32;
export const maxQuestion = 4000;
export const workflow = assistantWorkflow;
// History and deletion cover only exact, published Assistant workflows.
export const isChatWorkflow = (ref: string) =>
  hasToolResults(ref) ||
  ref === "assistant-chat@2" ||
  ref === "assistant-chat@1";
export const label = { key: "assistant.ui", value: "chat" };
export const prompts = {
  brief: [
    "Weekly brief",
    "What changed this week?",
    "Summarize activity, spend and review priorities over the last seven days.",
  ],
  spend: [
    "Explain spend",
    "Where did costs increase?",
    "Explain changes in LLM spend compared with the previous period. Mention missing costs.",
  ],
  review: [
    "Review summary",
    "Hypotheses, facts and findings",
    "Get the current summaries for hypotheses, facts and findings. Show the review backlog and severity breakdown. Include scope and snapshot time, and count facts within findings.",
  ],
  handoff: [
    "Draft a handoff",
    "Prepare a team update.",
    "Draft a short team handoff with completed work and open decisions.",
  ],
  compare: [
    "Compare projects",
    "Compare activity across projects.",
    "Compare the listed projects by spend and activity. Flag partial figures.",
  ],
} as const;
export type Intent = keyof typeof prompts | "message" | "tools";
export type Attachment = {
  name: string;
  text: string;
  projectId?: string;
  material?: Pick<ArtifactMetadata, "artifact" | "mediaType">;
};
export type Submission = {
  key: string;
  body: {
    expectedModelSelectionDigest?: string;
    workflow: string;
    labels: Record<string, string>;
    parameters: Record<string, string>;
  };
  activity?: Activity | undefined;
};
export interface Turn {
  runId: string;
  question: string;
  answer?: string;
  calls?: ToolCall[];
  omitted?: boolean;
  status?: string;
  activity?: Activity | undefined;
  documents?: string[];
  saved?: string;
}
export interface Conversation {
  id: string;
  projectId: string;
  name: string;
  draft: string;
  files: Attachment[];
  turns: Turn[];
  pinned: boolean;
  restored?: boolean;
  // A dismissed create error can still have committed on the Server.
  deliveryUnconfirmed?: boolean;
  sending: boolean;
  retry?: Submission | undefined;
  problem?: string | undefined;
}
export function blank(
  projectId = "",
  name = "",
  id = createMutationIdempotencyKey("chat"),
): Conversation {
  return {
    id,
    projectId,
    name,
    draft: "",
    files: [],
    turns: [],
    pinned: false,
    sending: false,
  };
}
export function conversationKey(projectId: string, id: string) {
  return projectId + "/" + id;
}

export type ChatRef = Pick<Conversation, "projectId" | "id">;
export const hasContent = (c: Conversation) =>
  !!(
    c.turns.length ||
    c.draft ||
    c.files.length ||
    c.pinned ||
    c.sending ||
    c.retry
  );

function belongs(run: RunSummary | RunStatus, chat: ChatRef) {
  return (
    isChatWorkflow(run.workflow) &&
    (run.projectId ?? "") === chat.projectId &&
    run.labels[label.key] === label.value &&
    run.labels["assistant.chat"] === chat.id
  );
}
// Chat labels are owner-wide. Keep both reads and removal within the exact
// workflow and scope, even if another Project has the same conversation ID.
export async function chatRunPage(
  api: PublicAPI,
  chat: ChatRef,
  cursor: string | undefined,
  signal: AbortSignal,
) {
  const page = await listRuns(
    api,
    {
      labelSelectors: [label, { key: "assistant.chat", value: chat.id }],
      ...(cursor ? { cursor } : {}),
    },
    signal,
  );
  return { ...page, items: page.items.filter((r) => belongs(r, chat)) };
}
export function readTurn(run: RunStatus, chat: Conversation): Turn {
  if (!belongs(run, chat) || !run.parameters?.question)
    throw new Error("This Run does not match the selected chat.");
  const t: Turn = { question: run.parameters.question, runId: run.runId };
  if (isTerminalRunState(run.state)) {
    const attempt = run.attempts.at(-1),
      result = attempt?.result;
    const answer =
      run.state === "succeeded" &&
      attempt?.stage === "reply" &&
      attempt.state === "succeeded" &&
      result?.outcome === "succeeded" &&
      !result.summarized
        ? result.summary.trim()
        : "";
    if (answer && hasToolResults(run.workflow)) {
      const reply = parseReply(answer, chat.projectId);
      if (reply) Object.assign(t, reply);
      else t.status = "Invalid Assistant response";
    } else if (answer) t.answer = answer;
    else
      t.status =
        run.state === "cancelled"
          ? "Cancelled"
          : run.state === "failed"
            ? "Response failed"
            : "No accepted response";
  }
  return t;
}
const encoder = new TextEncoder();
const bytes = (value: string) => encoder.encode(value).byteLength;
export const fileLimit = 24 * 1024;
export const maxFiles = 4;
export function validateFiles(files: Attachment[], projectId: string) {
  if (
    files.length > maxFiles ||
    files.reduce((n, f) => n + bytes(f.text), 0) > fileLimit
  )
    throw new Error("Choose up to four text files, 24 KiB total.");
  if (
    files.some(
      (f) =>
        !f.text.trim() ||
        f.text.includes("\0") ||
        f.name.length > 280 ||
        (f.projectId && f.projectId !== projectId),
    )
  )
    throw new Error("Choose non-empty text from the current project.");
}
export function submission(
  chat: Conversation,
  question: string,
  intent: Intent,
  activity?: Activity,
): Submission {
  if (
    !question.trim() ||
    question.includes("\0") ||
    Array.from(question).length > maxQuestion
  )
    throw new Error("Enter a question of up to 4,000 characters.");
  validateFiles(chat.files, chat.projectId);
  const history: { question: string; answer: string }[] = [];
  for (const t of chat.turns.slice(-6).reverse()) {
    if (!t.answer) continue;
    const pair = { question: t.question, answer: t.answer };
    if (bytes(JSON.stringify([pair, ...history])) > 12288) break;
    history.unshift(pair);
  }
  const parameters: Record<string, string> = {
    question,
    scope: chat.projectId ? chat.name : "All projects",
  };
  if (history.length) parameters.history = JSON.stringify(history);
  if (chat.files.length)
    parameters.documents = JSON.stringify(
      chat.files.map(({ name, text, projectId, material }) => ({
        name,
        text,
        projectId,
        revision: material?.artifact.revision,
      })),
    );
  if (activity) parameters.activity = JSON.stringify(activity);
  if (bytes(JSON.stringify(parameters)) > 65536)
    throw new Error(
      "Message and context are too large. Shorten the attachments or start a new chat.",
    );
  const labels = {
    [label.key]: label.value,
    "assistant.chat": chat.id,
    "assistant.intent": intent,
  };
  return {
    key: createMutationIdempotencyKey("assistant"),
    body: { workflow, parameters, labels },
    activity,
  };
}

export const titleOf = (c: Conversation) =>
  c.turns[0]?.question || c.draft || "New chat";
