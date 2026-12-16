import { createContext } from "react";
import {
  blank,
  conversationKey,
  type ChatRef,
  type Conversation,
} from "../modules/assistant/conversation";

// One instance per authenticated shell. No chat text, files or drafts in
// browser storage, navigation state or URLs. A Run is the durable record.
export class AssistantSession {
  private chats: Conversation[] = [];
  private listeners = new Set<() => void>();
  private active = "";
  private jobs = new Set<AbortController>();
  private key(chat: ChatRef) {
    return conversationKey(chat.projectId, chat.id);
  }
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };
  snapshot = () => this.chats;
  constructor() {
    this.select(blank());
  }
  current(projectId?: string) {
    return this.chats.find((c) =>
      projectId === undefined
        ? this.key(c) === this.active
        : c.projectId === projectId,
    );
  }
  select(chat: Conversation) {
    this.active = this.key(chat);
    this.chats = [
      chat,
      ...this.chats.filter((c) => this.key(c) !== this.active),
    ];
    // Old completed chats are still available from the paged Run history.
    this.chats = this.chats.filter(
      (c, i) =>
        i < 24 ||
        c.pinned ||
        c.sending ||
        c.retry ||
        c.draft ||
        c.files.length ||
        c.turns.some((t) => !t.status && !t.answer),
    );
    this.notify();
  }
  update(chat: Conversation, change: Partial<Conversation>) {
    this.chats = this.chats.map((c) =>
      this.key(c) === this.key(chat) ? { ...c, ...change } : c,
    );
    this.notify();
  }
  remove(chat: ChatRef) {
    const key = this.key(chat);
    const previous = this.chats.find((c) => this.key(c) === key);
    if (!previous) return;
    this.chats = this.chats.filter((c) => this.key(c) !== key);
    if (this.active === key) this.select(blank(chat.projectId, previous.name));
    else this.notify();
  }
  start() {
    const job = new AbortController();
    this.jobs.add(job);
    return { signal: job.signal, done: () => this.jobs.delete(job) };
  }
  dispose() {
    for (const job of this.jobs) job.abort();
    this.jobs.clear();
  }
  private notify() {
    for (const listener of this.listeners) listener();
  }
}
export const AssistantContext = createContext<AssistantSession | null>(null);
