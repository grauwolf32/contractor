import "./assistant.css";
import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { ToolPicker } from "./tools";
import { Composer } from "./composer";
import { Reply } from "./reply";
import { Link, useNavigate } from "react-router";
import { AssistantMark } from "../../app/assistant-mark";
import { Dialog } from "../../app/dialog";
import { Icon } from "../../app/icon";
import { Tool, type Show, type Panel } from "./controls";
import {
  titleOf,
  blank,
  maxTurns,
  prompts,
} from "../../modules/assistant/conversation";
import { Earlier, History } from "./history";
import { DeleteChatButton, DeleteChatDialog } from "./delete-chat";
import { Launch } from "./launch";
import { launchIntent } from "../../modules/assistant/operations";
import { Attach, Modal, ProjectPicker } from "./pickers";
import { useConversation, type ChatModel } from "./use-conversation";

const suggestions = [
  ["brief", "reports", "blue"],
  ["spend", "coins", "teal"],
  ["review", "checklist", "amber"],
  ["handoff", "docs", "violet"],
] as const;
function Suggestions({ model, drawer }: { model: ChatModel; drawer: boolean }) {
  return (
    <div className={drawer ? "mini" : "suggestions"}>
      {drawer && <h3>Ask about {model.name}</h3>}
      {suggestions.slice(0, drawer ? 3 : 4).map(([intent, icon, color]) => {
        const [title, detail, question] = prompts[intent];
        return (
          <button
            key={intent}
            className={drawer ? "ghost" : "suggest"}
            disabled={
              model.preview.blocked ||
              !model.allowed ||
              model.busy ||
              !!model.chat.retry
            }
            onClick={() => void model.send(question, intent)}
          >
            {drawer ? (
              <>
                <Icon name={icon} size={16} />
                {title}
              </>
            ) : (
              <>
                <span className={"symbol " + color}>
                  <Icon name={icon} size={20} />
                </span>
                <span>
                  <b>{title}</b>
                  <small>{detail}</small>
                </span>
              </>
            )}
            <Icon name="open" size={15} />
          </button>
        );
      })}
    </div>
  );
}

function ConversationView({
  model,
  close,
  show,
}: {
  model: ChatModel;
  close?: (() => void) | undefined;
  show: Show;
}) {
  const { chat, store, patch, name } = model;
  const scroll = useRef<HTMLDivElement>(null),
    navigate = useNavigate();
  const drawer = !!close,
    start = !chat.turns.length && !drawer;
  const last = chat.turns.at(-1);
  useLayoutEffect(() => {
    const el = scroll.current;
    if (el && last) {
      const current = el.lastElementChild?.lastElementChild;
      el.scrollTop =
        current instanceof HTMLElement
          ? Math.max(0, current.offsetTop - 16)
          : el.scrollHeight;
    }
  }, [last]);
  const composer = <Composer model={model} show={show} />;
  return (
    <section
      className={"conversation" + (drawer ? " drawer" : "")}
      aria-label="Assistant chat"
    >
      <div className="convTitle">
        {close ? (
          <>
            <AssistantMark />
            <b id="project-chat-title">Assistant</b>
            <span className="grow" />
            <DeleteChatButton model={model} chat={chat} />
            <Tool
              icon="compose"
              title="New project chat"
              click={() => store.select(blank(chat.projectId, name))}
            />
            <Tool
              icon="expand"
              title="Expand Assistant"
              click={() => {
                store.select(chat);
                void navigate("/assistant");
              }}
            />
            <Tool icon="close" title="Close Assistant" click={close} />
          </>
        ) : (
          <>
            <Tool
              style="mobile ib"
              icon="history"
              title="Chat history"
              click={() => show("history")}
            />
            <b className="truncate">{titleOf(chat)}</b>
            <span className="grow" />
            {chat.projectId && (
              <Link
                className="plain"
                aria-label="Open project"
                title="Open project"
                to={
                  "/projects/" +
                  encodeURIComponent(chat.projectId) +
                  "?assistant=open"
                }
              >
                <Icon name="projects" size={15} />
                <span>Open project</span>
              </Link>
            )}
            <Tool
              icon="pin"
              title={chat.pinned ? "Unpin chat" : "Pin for this session"}
              style={chat.pinned ? "pinned ib" : "ib"}
              click={() => patch({ pinned: !chat.pinned })}
            />
            <DeleteChatButton model={model} chat={chat} />
            <Tool
              style="mobile ib"
              icon="compose"
              title="Start new chat"
              click={() => store.select(blank(chat.projectId, name))}
            />
          </>
        )}
      </div>
      {drawer && (
        <div className="drawerScope">
          <span className="picon small violet">{name[0]}</span>
          <span className="truncate">{name}</span>
          <span className="grow" />
          <button className="plain" onClick={() => show("scope")}>
            Change scope <Icon name="chevron-down" size={12} />
          </button>
        </div>
      )}
      {start ? (
        <div className="scroll welcomeScroll">
          <div className="welcome">
            <div className="orbit">
              <AssistantMark large />
            </div>
            <h2>
              {chat.projectId ? "Ask about " + name : "What can I help with?"}
            </h2>
            <p>
              {chat.projectId
                ? "Work with your project’s materials, checks and reports."
                : "Explore your projects, understand costs and prepare reports."}
            </p>
            {composer}
            <Suggestions model={model} drawer={false} />
          </div>
        </div>
      ) : (
        <>
          <div className="scroll" ref={scroll}>
            <div className="messages">
              {!last && <Suggestions model={model} drawer />}
              {chat.restored && chat.turns.length < maxTurns && (
                <Earlier model={model} />
              )}
              {chat.turns.map((t) => (
                <Reply
                  key={t.runId}
                  model={model}
                  turn={t}
                  latest={t === last}
                />
              ))}
            </div>
          </div>
          {composer}
        </>
      )}
    </section>
  );
}

function Workspace({
  projectId,
  close,
}: {
  projectId?: string;
  close?: () => void;
}) {
  const model = useConversation(projectId);
  const { chat, store, patch, name } = model,
    navigate = useNavigate();
  const [panel, setPanel] = useState<Panel>();
  const dismiss = () => setPanel(undefined);
  return (
    <>
      {!close && <History model={model} finish={dismiss} />}
      <ConversationView
        key={chat.id}
        model={model}
        close={close}
        show={setPanel}
      />
      {panel === "tools" && <ToolPicker model={model} close={dismiss} />}
      {panel === "history" && (
        <Modal title="Chat history" close={dismiss}>
          <div className="assistant-ui">
            <History model={model} finish={dismiss} />
          </div>
        </Modal>
      )}
      {model.deleting && (
        <DeleteChatDialog model={model} target={model.deleting} />
      )}
      {(panel === "scope" || panel === "project") && (
        <Modal title="Choose project scope" close={dismiss}>
          <p>
            Changing scope starts a separate chat. Your current draft stays
            here.
          </p>
          <ProjectPicker
            global={panel === "scope"}
            choose={(id, projectName) => {
              if (id !== chat.projectId) {
                store.select(blank(id, projectName));
                if (close) void navigate("/assistant");
              }
              setPanel(panel === "project" ? "material" : undefined);
            }}
          />
        </Modal>
      )}
      {(panel === "material" || panel === "attach") && (
        <Attach
          local={panel === "attach"}
          chat={chat}
          close={dismiss}
          add={(files) => {
            patch({ files });
            dismiss();
          }}
        />
      )}
      {panel === "launch" && (
        <Launch
          name={name}
          projectId={chat.projectId}
          attachments={chat.files}
          suggestion={launchIntent(chat.draft) ?? null}
          close={dismiss}
        />
      )}
    </>
  );
}
export function AssistantRoute() {
  return (
    <div className="assistant-ui assistant-page">
      <Workspace />
    </div>
  );
}

const overlay = "(max-width: 1100px)";
function listen(change: () => void) {
  if (!window.matchMedia) return () => {};
  const media = window.matchMedia(overlay);
  media.addEventListener("change", change);
  return () => media.removeEventListener("change", change);
}
export default function AssistantPanel({
  projectId,
  onClose,
}: {
  projectId: string;
  onClose: () => void;
}) {
  const modal = useSyncExternalStore(
    listen,
    () => window.matchMedia?.(overlay).matches ?? false,
  );
  const view = <Workspace projectId={projectId} close={onClose} />;
  useEffect(() => {
    if (modal) return;
    function escape(e: KeyboardEvent) {
      if (
        e.key === "Escape" &&
        !e.defaultPrevented &&
        !document.querySelector('[role="dialog"]')
      )
        onClose();
    }
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [onClose, modal]);
  if (modal)
    return (
      <Dialog
        className="ui-dialog assistant-ui assistant-overlay"
        backdropClassName="assistant-overlay-backdrop"
        labelledBy="project-chat-title"
        onRequestClose={onClose}
        dismissOnBackdrop
      >
        {view}
      </Dialog>
    );
  return (
    <aside
      className="assistant-ui assistant-panel"
      aria-label="Project Assistant"
    >
      {view}
    </aside>
  );
}
