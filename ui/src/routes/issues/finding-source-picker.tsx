import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import type { ArtifactMetadata, ExactArtifactRef } from "../../api/artifacts";
import { usePublicAPI } from "../../api/context";
import { listProjectArtifactVersions } from "../../api/project-artifacts";
import { artifactScopeKeys } from "../../api/query-keys";
import { ErrorNotice } from "../../app/error-notice";
import { useCursorStack } from "../../app/pagination";
import { CursorControls } from "../../app/cursor-controls";
import { useProjectMaterials } from "../../modules/checks/materials";
import { Button } from "../../ui";
import { MaterialChooser } from "../artifacts/material-chooser";

/** The existing material chooser, then the selected binding's exact version pages. */
export function FindingSourcePicker({
  projectId,
  onSelect,
  onClose,
}: {
  projectId: string;
  onSelect: (source: ExactArtifactRef) => void;
  onClose: () => void;
}) {
  const api = usePublicAPI();
  const [archive, setArchive] = useState<ArtifactMetadata>();
  const materials = useProjectMaterials(projectId, !archive);
  const pages = useCursorStack();
  const versions = useQuery({
    queryKey: artifactScopeKeys({ kind: "project", id: projectId }).versions(
      archive?.artifact.namespace ?? "",
      archive?.artifact.name ?? "",
      pages.cursor,
    ),
    queryFn: ({ signal }) =>
      listProjectArtifactVersions(api, {
        projectId,
        namespace: archive!.artifact.namespace,
        name: archive!.artifact.name,
        signal,
        ...(pages.cursor ? { cursor: pages.cursor } : {}),
      }),
    enabled: !!archive,
    retry: false,
  });
  // Media type belongs to a version; a non-ZIP head can retain ZIP sources.
  const items =
    (archive
      ? versions.data?.items.filter(
          (item) => item.mediaType === "application/zip",
        )
      : materials.items) ?? [];
  const error = archive ? versions.error : materials.error;
  const pending = archive
    ? versions.isFetching
    : materials.loading || materials.loadingMore;
  const retry = () => {
    if (archive) void versions.refetch();
    else materials.retry();
  };
  return (
    <MaterialChooser
      key={archive ? JSON.stringify(archive.artifact) : "archives"}
      title={archive ? "Choose exact source version" : "Choose source material"}
      context={
        archive
          ? archive.artifact.name
          : "Choose a Project material, then its exact ZIP source version. Deployment mapping remains unverified."
      }
      items={items}
      scope={{ kind: "project", id: projectId }}
      onClose={onClose}
      onAttach={(item) => {
        if (archive) onSelect(item.artifact);
        else {
          pages.reset();
          setArchive(item);
        }
      }}
      attachLabel={archive ? "Use exact source version" : "Choose material"}
      listLabel={archive ? "Source versions" : "Project materials"}
      searchLabel={
        archive ? "Search loaded versions" : "Search loaded materials"
      }
      sourceControl={
        archive ? (
          <Button
            variant="ghost"
            onClick={() => {
              pages.reset();
              setArchive(undefined);
            }}
          >
            Back to materials
          </Button>
        ) : undefined
      }
      notice={error ? <ErrorNotice error={error} onRetry={retry} /> : undefined}
      empty={
        <p>
          {pending
            ? "Loading sources…"
            : "No source versions on this page. Follow the continuation when available."}
        </p>
      }
      listActions={
        archive ? (
          <CursorControls
            label="Source version pages"
            {...pages.controls(versions.data?.page)}
          />
        ) : materials.hasMore ? (
          <Button pending={pending} onClick={materials.loadMore}>
            More materials
          </Button>
        ) : null
      }
    />
  );
}
