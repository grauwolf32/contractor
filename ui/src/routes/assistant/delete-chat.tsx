import {
  useMutation,
  useQuery,
  useQueryClient,
  type InfiniteData,
} from "@tanstack/react-query";
import { usePublicAPI } from "../../api/context";
import { loadCompletePages } from "../../api/pages";
import { queryKeys } from "../../api/query-keys";
import { deleteRun, isTerminalRunState, type RunPage } from "../../api/runs";
import { plural } from "../../app/format";
import {
  chatRunPage,
  hasContent,
  titleOf,
  type Conversation,
} from "../../modules/assistant/conversation";
import { AlertDialog, Button } from "../../ui";
import { Tool } from "./controls";
import type { ChatModel, DeleteTarget } from "./use-conversation";

export function DeleteChatButton({
  model,
  chat,
  row = false,
}: {
  model: ChatModel;
  chat: Conversation | DeleteTarget;
  row?: boolean;
}) {
  const local = "turns" in chat;
  if (local && !hasContent(chat)) return null;
  const target = local
    ? {
        projectId: chat.projectId,
        id: chat.id,
        title: titleOf(chat),
        scope:
          chat === model.chat
            ? model.name
            : chat.projectId
              ? chat.name || "Project …" + chat.projectId.slice(-6)
              : "All projects",
        saved: chat.turns.length > 0 || !!chat.deliveryUnconfirmed,
      }
    : chat;
  return (
    <Tool
      icon="delete"
      title={row ? "Delete chat — " + target.title.slice(0, 80) : "Delete chat"}
      style="ib deleteChat"
      disabled={
        local &&
        (chat.sending || !!chat.retry || (chat === model.chat && model.busy))
      }
      click={() => model.setDeleting(target)}
    />
  );
}

export function DeleteChatDialog({
  model,
  target,
}: {
  model: ChatModel;
  target: DeleteTarget;
}) {
  const api = usePublicAPI(),
    client = useQueryClient();
  const { store, setDeleting } = model;
  // A restored chat may contain just one visible turn. Never use the loaded
  // sidebar or message list as the set of Runs to delete.
  const check = useQuery({
    queryKey: ["assistant", "delete", target.projectId, target.id],
    queryFn: ({ signal }) =>
      loadCompletePages(
        "Chat history",
        (cursor) => chatRunPage(api, target, cursor, signal),
        { signal },
      ),
    enabled: target.saved,
    gcTime: 0,
    staleTime: Infinity,
    retry: false,
  });
  const rows = check.data ?? [];
  const blocked = rows.some(
    (r) => !r.deletable || !isTerminalRunState(r.state),
  );
  const checking = target.saved && check.isFetching;
  const close = () => setDeleting(undefined);
  const deletion = useMutation({
    retry: false,
    mutationFn: async () => {
      if (!target.saved) {
        store.remove(target);
        return;
      }
      const job = store.start();
      const removed = new Set<string>();
      try {
        // Oldest first keeps the latest message available on partial failure.
        for (const run of rows.toReversed()) {
          job.signal.throwIfAborted();
          await deleteRun(api, run.runId);
          removed.add(run.runId);
        }
        job.signal.throwIfAborted();
        store.remove(target);
      } catch (error) {
        if (job.signal.aborted) return;
        // A lost response can mean the Server committed the deletion. Read
        // before retrying and never replay a DELETE automatically.
        const fresh = await check.refetch();
        if (job.signal.aborted) return;
        if (fresh.isSuccess) {
          const remaining = new Set(fresh.data.map((r) => r.runId));
          for (const row of rows)
            if (!remaining.has(row.runId)) removed.add(row.runId);
          if (!remaining.size) {
            store.remove(target);
            return;
          }
        }
        const chat = store
          .snapshot()
          .find((c) => c.id === target.id && c.projectId === target.projectId);
        if (chat && removed.size)
          store.update(chat, {
            turns: chat.turns.filter((t) => !removed.has(t.runId)),
          });
        throw error;
      } finally {
        job.done();
        if (!job.signal.aborted) {
          for (const id of removed) {
            client.removeQueries({ queryKey: ["assistant", "run", id] });
            client.removeQueries({ queryKey: queryKeys.runs.detail(id) });
          }
          // Hide confirmed removals even if the subsequent history read fails.
          const history = { queryKey: ["assistant", "history"] };
          await client.cancelQueries(history);
          client.setQueriesData<InfiniteData<RunPage>>(
            history,
            (data) =>
              data && {
                ...data,
                pages: data.pages.map((p) => ({
                  ...p,
                  items: p.items.filter((r) => !removed.has(r.runId)),
                })),
              },
          );
          void client.invalidateQueries(history);
          void client.invalidateQueries({ queryKey: queryKeys.runs.all });
          if (target.projectId)
            void client.invalidateQueries({ queryKey: queryKeys.projects.all });
        }
      }
    },
    onSuccess: close,
  });
  return (
    <AlertDialog
      eyebrow={target.scope}
      title="Delete chat?"
      confirmLabel="Delete chat"
      pendingLabel="Deleting…"
      pending={deletion.isPending}
      confirmDisabled={
        target.saved && (!check.isSuccess || checking || blocked)
      }
      onCancel={close}
      onConfirm={() => deletion.mutate()}
      error={
        check.isError || blocked || deletion.isError ? (
          <div role="alert">
            {check.isError
              ? "Could not verify the full chat history."
              : blocked
                ? "Some messages cannot be deleted yet. Wait for active responses to finish or stop them in the chat."
                : "Deletion was interrupted. Some messages may already have been deleted. Review the remaining count before trying again."}
            {(blocked || check.isError) && (
              <Button
                size="sm"
                variant="link"
                disabled={checking}
                onClick={() => void check.refetch()}
              >
                Check again
              </Button>
            )}
          </div>
        ) : null
      }
    >
      <p className="assistant-delete-title">{target.title}</p>
      {!target.saved ? (
        <p>This will discard the draft and any attachments.</p>
      ) : checking ? (
        <p role="status">Checking all messages…</p>
      ) : (
        check.isSuccess && (
          <p>
            {rows.length
              ? `This permanently deletes ${plural(rows.length, "message")} and the associated Run history, including any draft.`
              : "No messages remain on the server. Remove this chat from your session?"}
          </p>
        )
      )}
      {target.saved && (
        <p>Saved materials, checks and other workflows will stay.</p>
      )}
    </AlertDialog>
  );
}
