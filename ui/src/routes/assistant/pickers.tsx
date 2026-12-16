import {
  useInfiniteQuery,
  useMutation,
  useQueryClient,
} from "@tanstack/react-query";
import { useId, useState, type ReactNode } from "react";
import {
  ARTIFACT_NAME_PATTERN,
  type ArtifactMetadata,
} from "../../api/artifacts";
import { usePublicAPI } from "../../api/context";
import { nextPageCursor } from "../../api/pages";
import { listProjects } from "../../api/projects";
import {
  downloadProjectArtifact,
  listProjectArtifacts,
  writeProjectArtifact,
} from "../../api/project-artifacts";
import { queryKeys } from "../../api/query-keys";
import { artifactDetailPath } from "../../app/artifact-path";
import { Dialog, DialogHeader } from "../../app/dialog";
import { formatBytes } from "../../app/format";
import { Icon } from "../../app/icon";
import {
  fileLimit,
  validateFiles,
  type Attachment,
  type Conversation,
} from "../../modules/assistant/conversation";

export function Modal({
  title,
  close,
  children,
  locked = false,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
  locked?: boolean;
}) {
  const id = useId();
  return (
    <Dialog
      className="ui-dialog assistant-modal"
      labelledBy={id}
      onRequestClose={() => {
        if (!locked) close();
      }}
      dismissOnBackdrop
    >
      <DialogHeader
        id={id}
        title={title}
        close={{ label: "Close dialog", onClose: close, disabled: locked }}
      />
      {children}
    </Dialog>
  );
}

function Choices({
  name,
  query,
  children,
  empty,
}: {
  name: string;
  query: {
    isError: boolean;
    isFetching: boolean;
    hasNextPage: boolean;
    fetchNextPage: () => unknown;
    refetch: () => unknown;
  };
  children: ReactNode;
  empty: boolean;
}) {
  return (
    <div className="as-choices">
      {children}
      {query.isFetching ? (
        <p role="status">Loading {name}…</p>
      ) : query.isError ? (
        <p role="alert">
          Could not load {name}.{" "}
          <button
            onClick={() =>
              void (query.hasNextPage ? query.fetchNextPage() : query.refetch())
            }
          >
            Retry
          </button>
        </p>
      ) : (
        <>
          {empty && (
            <p>
              No matching {name}{" "}
              {query.hasNextPage ? "on the loaded pages" : "found"}.
            </p>
          )}
          {query.hasNextPage && (
            <button onClick={() => void query.fetchNextPage()}>
              Load more {name}
            </button>
          )}
        </>
      )}
    </div>
  );
}
export function ProjectPicker({
  choose,
  global = false,
}: {
  choose: (id: string, name: string) => void;
  global?: boolean;
}) {
  const api = usePublicAPI(),
    [search, setSearch] = useState("");
  const query = useInfiniteQuery({
    queryKey: ["assistant", "projects"],
    initialPageParam: "",
    queryFn: ({ signal, pageParam }) =>
      listProjects(
        api,
        { kind: "project", ...(pageParam ? { cursor: pageParam } : {}) },
        signal,
      ),
    getNextPageParam: (p) => nextPageCursor(p.page),
  });
  const items =
    query.data?.pages
      .flatMap((p) => p.items)
      .filter(
        (p) =>
          p.lifecycle === "active" &&
          p.kind === "project" &&
          p.name.toLowerCase().includes(search.trim().toLowerCase()),
      ) ?? [];
  return (
    <>
      <input
        type="search"
        aria-label="Search projects"
        placeholder="Search projects"
        value={search}
        onChange={(e) => setSearch(e.target.value)}
      />
      {global && !search && (
        <button className="as-choice" onClick={() => choose("", "")}>
          <Icon name="layers" />
          All projects
        </button>
      )}
      <Choices query={query} empty={!items.length} name="projects">
        {items.map((p) => (
          <button
            className="as-choice"
            key={p.projectId}
            onClick={() => choose(p.projectId, p.name)}
          >
            <Icon name="projects" />
            <span>
              {p.name}
              <small>{p.projectId}</small>
            </span>
          </button>
        ))}
      </Choices>
    </>
  );
}
export function MaterialPicker({
  projectId,
  accept,
  choose,
}: {
  projectId: string;
  accept: (item: ArtifactMetadata) => boolean;
  choose: (item: ArtifactMetadata) => void;
}) {
  const api = usePublicAPI(),
    [search, setSearch] = useState("");
  const query = useInfiniteQuery({
    queryKey: [...queryKeys.projects.artifacts.all(projectId), "assistant"],
    initialPageParam: "",
    queryFn: ({ signal, pageParam }) =>
      listProjectArtifacts(api, {
        projectId,
        signal,
        limit: 50,
        order: "material",
        ...(pageParam ? { cursor: pageParam } : {}),
      }),
    getNextPageParam: (p) => nextPageCursor(p.page),
  });
  const items =
    query.data?.pages
      .flatMap((p) => p.items)
      .filter(
        (m) =>
          m.current &&
          accept(m) &&
          (m.artifact.namespace + "/" + m.artifact.name)
            .toLowerCase()
            .includes(search.trim().toLowerCase()),
      ) ?? [];
  return (
    <>
      <input
        type="search"
        aria-label="Search materials"
        placeholder="Search materials"
        value={search}
        onChange={(e) => setSearch(e.target.value)}
      />
      <Choices query={query} empty={!items.length} name="materials">
        {items.map((m) => (
          <button
            className="as-choice"
            key={m.artifact.namespace + "/" + m.artifact.name}
            onClick={() => choose(m)}
          >
            <Icon name="docs" />
            <span>
              {m.artifact.namespace}/{m.artifact.name}
              <small>
                {m.mediaType} · {formatBytes(m.size)} · {m.artifact.revision}
              </small>
            </span>
          </button>
        ))}
      </Choices>
    </>
  );
}
const readable = [
  "text/plain",
  "text/markdown",
  "text/csv",
  "application/json",
  "application/yaml",
  "text/vnd.likec4",
];
export function Attach({
  chat,
  add,
  local,
  close,
}: {
  chat: Conversation;
  add: (files: Attachment[]) => void;
  local: boolean;
  close: () => void;
}) {
  const api = usePublicAPI();
  const [controller] = useState(() => new AbortController());
  const read = useMutation({
    retry: false,
    mutationFn: async (value: File | ArtifactMetadata) => {
      if (value.size > fileLimit) throw new Error("Choose a smaller document.");
      const file =
        value instanceof File
          ? value
          : (
              await downloadProjectArtifact(
                api,
                chat.projectId,
                value,
                controller.signal,
              )
            ).blob;
      const text = new TextDecoder("utf-8", { fatal: true }).decode(
        await file.arrayBuffer(),
      );
      const next =
        value instanceof File
          ? { name: value.name, text }
          : {
              name: value.artifact.namespace + "/" + value.artifact.name,
              projectId: chat.projectId,
              material: {
                artifact: value.artifact,
                mediaType: value.mediaType,
              },
              text,
            };
      const files = [...chat.files, next];
      validateFiles(files, chat.projectId);
      return files;
    },
  });
  function select(value: File | ArtifactMetadata) {
    read.mutate(value, { onSuccess: add });
  }
  return (
    <Modal
      title={local ? "Attach a file" : "Add project material"}
      close={() => {
        controller.abort();
        close();
      }}
    >
      <p>
        Up to four text documents, 24 KiB total. The model receives their
        content when you send. Keep sensitive data out of chat.
      </p>
      {read.error && (
        <p role="alert">
          Could not attach the document. Check the size and UTF-8 encoding.
        </p>
      )}
      {read.isPending ? (
        <p role="status">Reading document…</p>
      ) : local ? (
        <input
          type="file"
          aria-label="Choose local file"
          accept=".txt,.md,.csv,.json,.yaml,.yml,.c4"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) select(f);
          }}
        />
      ) : (
        <MaterialPicker
          projectId={chat.projectId}
          accept={(m) =>
            m.size <= fileLimit && readable.includes(m.mediaType.split(";")[0]!)
          }
          choose={select}
        />
      )}
    </Modal>
  );
}

export function Save({
  text,
  chat,
  close,
  saved,
}: {
  text: string;
  chat: Conversation;
  close: () => void;
  saved: (path: string) => void;
}) {
  const api = usePublicAPI(),
    client = useQueryClient();
  const [project, setProject] = useState({
    id: chat.projectId,
    name: chat.name,
  });
  const [name, setName] = useState(
    "brief-" + new Date().toISOString().slice(0, 10) + ".md",
  );
  const [content, setContent] = useState(text);
  const write = useMutation({
    retry: false,
    mutationFn: () =>
      writeProjectArtifact(api, {
        projectId: project.id,
        namespace: "assistant",
        name,
        mediaType: "text/markdown",
        payload: new Blob([content], { type: "text/markdown" }),
      }),
    onSuccess: ({ artifact }) => {
      void client.invalidateQueries({
        queryKey: queryKeys.projects.artifacts.all(project.id),
      });
      saved(artifactDetailPath({ kind: "project", id: project.id }, artifact));
    },
  });
  return (
    <Modal title="Save to Materials" close={close} locked={write.isPending}>
      {!project.id ? (
        <ProjectPicker choose={(id, name) => setProject({ id, name })} />
      ) : (
        <>
          <p>
            {project.name} · New Markdown file in <strong>assistant</strong>
          </p>
          <label>
            File name
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              disabled={write.isPending}
            />
          </label>
          <label>
            Review the draft
            <textarea
              rows={9}
              value={content}
              onChange={(e) => setContent(e.target.value)}
              disabled={write.isPending}
            />
          </label>
          {write.error && (
            <p role="alert">
              Save not confirmed. Check Materials before retrying. Existing
              files cannot be overwritten.
            </p>
          )}
          <button
            className="as-submit"
            disabled={
              write.isPending ||
              !ARTIFACT_NAME_PATTERN.test(name) ||
              !content.trim()
            }
            onClick={() => write.mutate()}
          >
            Save to Materials
          </button>
        </>
      )}
    </Modal>
  );
}
