import { useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";

import { listArtifacts, type ArtifactWriteResponse } from "../api/artifacts";
import { usePublicAPI } from "../api/context";
import { queryKeys } from "../api/query-keys";
import { ContextLink } from "../app/context-navigation";
import { CursorControls } from "../app/cursor-controls";
import { formatBytes } from "../app/format";
import { useCursorStack } from "../app/pagination";
import { QueryView } from "../app/query-view";
import { RecordedTime } from "../app/recorded-time";
import { RefreshButton } from "../app/refresh-button";
import { Button, EmptyState } from "../ui";
import { ArtifactStoredNotice } from "./artifacts/bindings";
import { artifactDetailPath } from "../app/artifact-path";
import { LibrarySearch, LibrarySectionHeader } from "./catalog/library-parts";
import { SkillDescription } from "./skill-description";
import { SkillUploadDialog } from "./skill-upload-dialog";

import "./skills.css";

const SKILL_NAMESPACE = "skills";

/** Library → Skills: global Skill packages and their upload. */
export function SkillsRoute() {
  const api = usePublicAPI();
  const heading = useId();
  const listHeading = useId();
  const pages = useCursorStack();
  const [search, setSearch] = useState("");
  const [uploadOpen, setUploadOpen] = useState(false);
  const [written, setWritten] = useState<ArtifactWriteResponse | null>(null);
  const cursor = pages.cursor;
  const query = useQuery({
    queryKey: queryKeys.artifacts.list(SKILL_NAMESPACE, cursor),
    queryFn: () =>
      listArtifacts(api, {
        namespace: SKILL_NAMESPACE,
        ...(cursor === undefined ? {} : { cursor }),
      }),
  });

  const matches =
    query.data?.items.filter((item) =>
      item.artifact.name.toLowerCase().includes(search.trim().toLowerCase()),
    ) ?? [];
  return (
    <section className="library-section skills-page" aria-labelledby={heading}>
      <LibrarySectionHeader
        id={heading}
        title="Skills"
        description="Reusable instructions and files for your agents across Projects."
        actions={
          <>
            <RefreshButton
              isFetching={query.isFetching}
              onRefresh={() => void query.refetch()}
              label="Refresh"
            />
            <Button variant="primary" onClick={() => setUploadOpen(true)}>
              Upload Skills
            </Button>
          </>
        }
      />

      {uploadOpen ? (
        <SkillUploadDialog
          onClose={() => setUploadOpen(false)}
          onWritten={(result) => {
            setWritten(result);
            pages.reset();
            setUploadOpen(false);
          }}
        />
      ) : null}

      {written === null ? null : (
        <ArtifactStoredNotice
          title="Global Skill revision stored."
          artifact={written.artifact}
          returnLabel="Skills"
          to={artifactDetailPath({ kind: "user" }, written.artifact)}
        />
      )}

      <section
        className="library-panel skill-library"
        aria-labelledby={listHeading}
      >
        <header className="library-panel-header">
          <div>
            <h3 id={listHeading} className="library-block-title">
              Current packages
            </h3>
            <p className="ui-caption">
              Each package holds a SKILL.md and its files. Open one to read it
              or to see earlier revisions.
            </p>
          </div>
          <LibrarySearch
            label="Search Skills"
            placeholder={
              cursor || query.data?.page.hasMore
                ? "Search this page…"
                : "Search Skills…"
            }
            value={search}
            onChange={setSearch}
          />
        </header>
        <QueryView
          query={query}
          loading={
            <p className="ui-caption" aria-live="polite">
              Loading Skills…
            </p>
          }
          errorContext="Could not load Skills"
          isEmpty={(queryData) => queryData.items.length === 0}
          empty={
            <EmptyState title="No global Skill packages found.">
              Upload a Skill ZIP to create the first package. Skills bundled
              with the server configuration can also be added when the server
              starts.
            </EmptyState>
          }
        >
          {() =>
            matches.length === 0 ? (
              <EmptyState
                title="No matching Skills"
                action={
                  <Button size="sm" onClick={() => setSearch("")}>
                    Clear search
                  </Button>
                }
              >
                Try another package name on this page.
              </EmptyState>
            ) : (
              <ul className="skill-list">
                {matches.map((item) => (
                  <li className="skill-row" key={item.artifact.name}>
                    <div className="skill-row-main">
                      <ContextLink
                        className="skill-row-name"
                        returnLabel="Skills"
                        to={`/artifacts/skills/${encodeURIComponent(item.artifact.name)}`}
                      >
                        {item.artifact.name}
                      </ContextLink>
                      <SkillDescription metadata={item} />
                    </div>
                    <div className="skill-row-side">
                      <span className="skill-package-size">
                        {formatBytes(item.size)} · Skill package
                      </span>
                      <details className="skill-revision">
                        <summary>Current revision</summary>
                        <code>{item.artifact.revision}</code>
                        <small>
                          <RecordedTime value={item.createdAt} />
                        </small>
                      </details>
                    </div>
                  </li>
                ))}
              </ul>
            )
          }
        </QueryView>
        <CursorControls
          label="Skill package pages"
          {...pages.controls(query.data?.page)}
        />
      </section>
    </section>
  );
}
