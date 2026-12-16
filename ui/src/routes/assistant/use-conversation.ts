import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useContext, useEffect, useState, useSyncExternalStore } from "react";
import { usePublicAPI } from "../../api/context";
import { PublicAPIError } from "../../api/error";
import { getProject } from "../../api/projects";
import { queryKeys } from "../../api/query-keys";
import { cancelRun, getRun, type RunStatus } from "../../api/runs";
import { createRun, createProjectRun } from "../../api/workflows";
import { AssistantContext } from "../../app/assistant-session";
import { pollInterval } from "../../app/polling";
import { readActivity } from "../../modules/assistant/activity";
import { useModelPreview } from "../projects/model-preview";
import {
  workflow,
  maxTurns,
  blank,
  readTurn,
  submission,
  type ChatRef,
  type Conversation,
  type Intent,
  type Submission,
} from "../../modules/assistant/conversation";

export type DeleteTarget = ChatRef & {
  title: string;
  scope: string;
  saved: boolean;
};

function useSessionChats() {
  const store = useContext(AssistantContext);
  if (!store) throw new Error("Missing Assistant session");
  return store;
}
export function useConversation(projectId?: string) {
  const store = useSessionChats(),
    api = usePublicAPI(),
    client = useQueryClient();
  const chats = useSyncExternalStore(store.subscribe, store.snapshot);
  const [initial] = useState(() => blank(projectId));
  const [deleting, setDeleting] = useState<DeleteTarget>();
  const chat = store.current(projectId) ?? initial;
  useEffect(() => {
    if (!store.current(projectId)) store.select(initial);
  }, [store, initial, projectId]);
  const patch = (change: Partial<Conversation>) => store.update(chat, change);
  const project = useQuery({
    queryKey: queryKeys.projects.detail(chat.projectId),
    enabled: !!chat.projectId,
    queryFn: ({ signal }) => getProject(api, chat.projectId, signal),
  });
  const allowed =
    !chat.projectId ||
    (!project.error &&
      project.data?.kind === "project" &&
      project.data.lifecycle === "active");
  const preview = useModelPreview(chat.projectId, "workflow", workflow);
  const name = chat.projectId
    ? (project.data?.name ?? (chat.name || "Project"))
    : "All projects";
  const last = chat.turns.at(-1),
    waiting = last && !last.answer && !last.status ? last : undefined;
  const status = useQuery({
    queryKey: ["assistant", "run", waiting?.runId],
    enabled: !!waiting && allowed,
    queryFn: async ({ signal }) => {
      const run = await getRun(api, waiting!.runId, signal);
      return { state: run.state, turn: readTurn(run, chat) };
    },
    retry: false,
    refetchInterval: pollInterval<{
      state: RunStatus["state"];
      turn: ReturnType<typeof readTurn>;
    }>({ interval: 2000, settled: (r) => !!(r.turn.answer || r.turn.status) }),
  });
  const response = status.data?.turn;
  useEffect(() => {
    if (
      !waiting ||
      !response ||
      response.runId !== waiting.runId ||
      !(response.answer || response.status)
    )
      return;
    store.update(chat, {
      turns: chat.turns.map((t) =>
        t.runId === response.runId ? { ...t, ...response } : t,
      ),
      problem: undefined,
    });
    void client.invalidateQueries({ queryKey: ["assistant", "history"] });
    void client.invalidateQueries({ queryKey: queryKeys.runs.all });
  }, [waiting, response, chat, store, client]);
  const busy = !!waiting || chat.sending;
  async function send(
    question: string,
    intent: Intent = "message",
    retry?: Submission,
  ) {
    if (
      !allowed ||
      (!retry && preview.blocked) ||
      busy ||
      (!retry && chat.retry) ||
      !question.trim() ||
      chat.turns.length >= maxTurns
    )
      return;
    const job = store.start();
    let selected = retry;
    patch({ sending: true, problem: undefined, name });
    try {
      if (!selected) {
        const activity =
          intent === "review" ||
          intent === "tools" ||
          (chat.files.length && intent === "message")
            ? undefined
            : await readActivity(api, chat.projectId, job.signal);
        selected = submission(
          { ...chat, name },
          question.trim(),
          intent,
          activity,
        );
        Object.assign(selected.body, preview.precondition);
      }
      job.signal.throwIfAborted();
      const run = chat.projectId
        ? await createProjectRun(
            api,
            chat.projectId,
            selected.body,
            selected.key,
          )
        : await createRun(api, selected.body, selected.key);
      if (job.signal.aborted) return;
      patch({
        sending: false,
        retry: undefined,
        draft: intent === "message" ? "" : chat.draft,
        files: [],
        turns: [
          ...chat.turns,
          {
            runId: run.runId,
            question: selected.body.parameters.question!,
            activity: selected.activity,
            documents: chat.files.map((f) => f.name),
          },
        ],
      });
      void client.invalidateQueries({ queryKey: ["assistant", "history"] });
    } catch (e) {
      if (job.signal.aborted) return;
      preview.rejected(e);
      const refused =
        e instanceof PublicAPIError && e.status >= 400 && e.status < 500;
      patch({
        sending: false,
        retry: refused ? undefined : selected,
        deliveryUnconfirmed:
          chat.deliveryUnconfirmed || (!refused && !!selected),
        problem: refused
          ? e.status === 412
            ? "Review the updated model selection before sending again."
            : e.status === 404
              ? `Assistant or this project is unavailable. Check that ${workflow} is installed.`
              : e.message
          : selected
            ? "Run creation was not confirmed. Retry with the same request to avoid a second charge."
            : e instanceof Error
              ? e.message
              : "Could not prepare the message.",
      });
    } finally {
      job.done();
    }
  }
  async function stop() {
    if (!waiting) return;
    patch({ sending: true, problem: undefined });
    try {
      await cancelRun(api, waiting.runId, "Stopped by the chat owner");
    } catch {
      patch({
        problem: "Cancellation was not confirmed. Check the Run status.",
      });
    } finally {
      patch({ sending: false });
      void status.refetch();
    }
  }
  return {
    store,
    deleting,
    setDeleting,
    chats,
    chat,
    patch,
    name,
    allowed,
    project,
    preview,
    waiting,
    busy,
    status,
    send,
    stop,
  };
}
export type ChatModel = ReturnType<typeof useConversation>;
