import { useInfiniteQuery, useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { usePublicAPI } from "../../api/context";
import { nextPageCursor } from "../../api/pages";
import { getRun, listRuns, type RunSummary } from "../../api/runs";
import { formatShortDateTime, plural } from "../../app/format";
import { Icon } from "../../app/icon";
import {
  titleOf,
  blank,
  conversationKey,
  label,
  prompts,
  readTurn,
  workflow,
  type Conversation,
} from "../../modules/assistant/conversation";
import type { ChatModel } from "./use-conversation";

const keyOf = (c: Conversation) => conversationKey(c.projectId, c.id);
function summaryOf(r: RunSummary) {
  const kind = r.labels["assistant.intent"];
  const title =
    Object.entries(prompts).find(([key]) => key === kind)?.[1][0] ??
    "Conversation";
  return title + " · " + formatShortDateTime(r.createdAt);
}

export function History({
  model,
  finish,
}: {
  model: ChatModel;
  finish: () => void;
}) {
  const { store, chats, chat } = model,
    api = usePublicAPI();
  const [search, setSearch] = useState("");
  const query = useInfiniteQuery({
    queryKey: ["assistant", "history"],
    initialPageParam: "",
    queryFn: ({ signal, pageParam }) =>
      listRuns(
        api,
        {
          labelSelectors: [label],
          ...(pageParam ? { cursor: pageParam } : {}),
        },
        signal,
      ),
    getNextPageParam: (p) => nextPageCursor(p.page),
    retry: false,
  });
  const open = useMutation({
    retry: false,
    mutationFn: async (r: RunSummary) => {
      const c = blank(r.projectId, "", r.labels["assistant.chat"]);
      const job = store.start();
      try {
        const detail = await getRun(api, r.runId, job.signal);
        job.signal.throwIfAborted();
        return { ...c, restored: true, turns: [readTurn(detail, c)] };
      } finally {
        job.done();
      }
    },
  });
  function choose(c: Conversation) {
    store.select(c);
    finish();
  }
  const seen = new Set(chats.map(keyOf)),
    saved: RunSummary[] = [];
  for (const p of query.data?.pages ?? [])
    for (const r of p.items) {
      const id = r.labels["assistant.chat"];
      if (!id || r.workflow !== workflow || !/^chat-ui-[0-9a-f]{32}$/.test(id))
        continue;
      const key = conversationKey(r.projectId ?? "", id);
      if (!seen.has(key)) {
        seen.add(key);
        saved.push(r);
      }
    }
  const matches = (text: string) =>
    text.toLowerCase().includes(search.trim().toLowerCase());
  const local = chats.filter(
    (c) =>
      (c.turns.length ||
        c.draft ||
        c.files.length ||
        c.pinned ||
        c.sending ||
        c.retry) &&
      matches(titleOf(c) + " " + c.name),
  );
  return (
    <aside className="sidebar" aria-label="Assistant history">
      <div className="sideTitle">
        <h1>Assistant</h1>
        <button
          className="ghost ib"
          aria-label="New chat"
          title="New chat"
          onClick={() => choose(blank(chat.projectId, model.name))}
        >
          <Icon name="compose" size={17} />
        </button>
      </div>
      <label className="search">
        <Icon name="search" size={15} />
        <input
          aria-label="Search chats"
          placeholder="Search chats"
          type="search"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </label>
      <div className="histList">
        {[true, false].map((pin) => {
          const group = local.filter((c) => c.pinned === pin);
          if (!group.length) return null;
          return (
            <section key={String(pin)}>
              <div className="sectionLabel">
                {pin ? "Pinned" : "This session"}
              </div>
              {group.map((c) => (
                <button
                  className={
                    "chatRow" + (keyOf(c) === keyOf(chat) ? " active" : "")
                  }
                  aria-current={keyOf(c) === keyOf(chat)}
                  key={keyOf(c)}
                  onClick={() => choose(c)}
                >
                  <Icon name={pin ? "pin" : "chat"} size={16} />
                  <span>
                    <b>{titleOf(c)}</b>
                    <small>
                      {c.projectId ? c.name || "Project" : "All projects"} ·{" "}
                      {c.turns.length
                        ? plural(c.turns.length, "message")
                        : "Draft"}
                    </small>
                  </span>
                </button>
              ))}
            </section>
          );
        })}
        <div className="sectionLabel">Run history</div>
        {saved
          .filter((r) => matches(summaryOf(r) + " " + (r.projectId ?? "")))
          .map((r) => (
            <button
              key={r.runId}
              className="chatRow"
              disabled={open.isPending}
              onClick={() => open.mutate(r, { onSuccess: choose })}
            >
              <Icon name="history" size={16} />
              <span>
                <b>{summaryOf(r)}</b>
                <small>
                  {r.projectId
                    ? "Project …" + r.projectId.slice(-6)
                    : "All projects"}{" "}
                  · {r.state}
                </small>
              </span>
            </button>
          ))}
        {open.error && <p role="alert">Could not open this conversation.</p>}
        {query.isError ? (
          <button
            className="plain"
            onClick={() =>
              void (query.hasNextPage ? query.fetchNextPage() : query.refetch())
            }
          >
            Retry history
          </button>
        ) : query.isFetching ? (
          <p className="note">Loading chats…</p>
        ) : query.hasNextPage ? (
          <button className="plain" onClick={() => void query.fetchNextPage()}>
            Load more chats
          </button>
        ) : !saved.length && !local.length ? (
          <p className="note">Your conversations will appear here.</p>
        ) : null}
      </div>
    </aside>
  );
}

// Load exactly one previous reply per explicit request. Never treat a
// user-supplied "history" parameter as an accepted model response.
export function Earlier({ model }: { model: ChatModel }) {
  const { chat, patch } = model,
    api = usePublicAPI();
  const list = useInfiniteQuery({
    queryKey: ["assistant", "history", chat.id, chat.projectId],
    initialPageParam: "",
    queryFn: ({ signal, pageParam }) =>
      listRuns(
        api,
        {
          labelSelectors: [label, { key: "assistant.chat", value: chat.id }],
          ...(pageParam ? { cursor: pageParam } : {}),
        },
        signal,
      ),
    getNextPageParam: (p) => nextPageCursor(p.page),
    retry: false,
  });
  const earlier = list.data?.pages
    .flatMap((p) => p.items)
    .find(
      (r) =>
        r.workflow === workflow &&
        (r.projectId ?? "") === chat.projectId &&
        !chat.turns.some((t) => t.runId === r.runId),
    );
  const read = useMutation({
    retry: false,
    mutationFn: async (r: RunSummary) =>
      readTurn(await getRun(api, r.runId), chat),
  });
  if (!earlier && !list.hasNextPage && !list.error) return null;
  return (
    <button
      className="plain"
      disabled={model.busy || read.isPending || list.isFetching}
      onClick={() => {
        if (earlier)
          read.mutate(earlier, {
            onSuccess: (t) => patch({ turns: [t, ...chat.turns] }),
          });
        else if (list.hasNextPage) void list.fetchNextPage();
        else void list.refetch();
      }}
    >
      {read.error || list.error ? "Retry history" : "Load earlier message"}
    </button>
  );
}
