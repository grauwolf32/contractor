import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import type { ArtifactArchiveScope } from "../../api/artifact-archive";
import type { FindingProposalReceipt } from "../../api/audits";
import { usePublicAPI } from "../../api/context";
import { artifactScopeKeys } from "../../api/query-keys";
import { scopedArtifactAPI } from "../../api/scoped-artifacts";
import { canShowEvidenceSnippet } from "./evidence";
import { saveBlob } from "../../app/download";
import { ErrorNotice } from "../../app/error-notice";
import { formatBytes } from "../../app/format";
import { Icon } from "../../app/icon";
import { Button, IconButton, IdChip, TechnicalDetails } from "../../ui";
import { artifactDetailPath } from "../../app/artifact-path";
import { ArtifactPreviewPanel } from "../artifacts/preview";
import { EvidenceReader } from "./evidence-reader";
import { formatLabel } from "../artifacts/kinds";
import "./evidence-file.css";
import {
  canPreviewArtifact,
  HTTP_EXCHANGE_MEDIA_TYPE,
} from "../../api/artifacts";

type Evidence = FindingProposalReceipt["evidence"][number];

/** Exact retained scope takes precedence over the possibly deleted source Run. */
export function FindingEvidenceFile({
  source,
  index,
  snippet = false,
}: {
  source: FindingProposalReceipt;
  index: number;
  snippet?: boolean;
}) {
  const receipt = source;
  const evidence = receipt.projectEvidence?.[index];
  if (evidence === undefined) return null;
  const scope: ArtifactArchiveScope | undefined =
    receipt.projectId === undefined
      ? undefined
      : { kind: "project", id: receipt.projectId };
  const evidenceId = receipt.document.evidence_ids[index];
  const label = evidenceId ?? `evidence ${index + 1}`;
  const caption =
    evidence.mediaType === HTTP_EXCHANGE_MEDIA_TYPE
      ? "Request and available response"
      : evidenceId !== undefined &&
          receipt.document.http_exchanges?.some(
            (exchange) => exchange.response_body_evidence_id === evidenceId,
          )
        ? "Response body"
        : undefined;
  return (
    <EvidenceFile
      key={JSON.stringify([scope, evidence.ref])}
      evidence={evidence}
      scope={scope}
      label={label}
      caption={caption}
      snippet={snippet}
    />
  );
}

export function EvidenceFile({
  evidence,
  scope,
  label,
  caption,
  snippet = false,
}: {
  evidence: Evidence;
  scope: ArtifactArchiveScope | undefined;
  snippet?: boolean;
  label: string;
  caption?: string | undefined;
}) {
  const { namespace, name, revision } = evidence.ref;
  const identifier = `${namespace}/${name}@${revision}`;
  return (
    <div className="issues-evidence-file" data-snippet={snippet || undefined}>
      {scope === undefined ? (
        <>
          <div className="issues-evidence-toolbar">
            <EvidenceName evidence={evidence} label={label} caption={caption} />
            <p className="ui-caption">Source is unavailable.</p>
          </div>
        </>
      ) : (
        <AvailableEvidence
          evidence={evidence}
          scope={scope}
          label={label}
          caption={caption}
          identifier={identifier}
          snippet={snippet}
        />
      )}
      <div className="issues-evidence-footer">
        <TechnicalDetails summary="Details">
          <code>{identifier}</code>
          <div className="ui-caption">{evidence.mediaType}</div>
        </TechnicalDetails>
        {scope !== undefined && (
          <Link
            to={artifactDetailPath(scope, evidence.ref)}
            aria-label={
              evidence.mediaType === HTTP_EXCHANGE_MEDIA_TYPE
                ? "Open HTTP exchange"
                : `Open artifact for ${label}`
            }
          >
            Open artifact →
          </Link>
        )}
      </div>
    </div>
  );
}
function EvidenceName({
  evidence,
  label,
  caption,
}: {
  evidence: Evidence;
  label: string;
  caption?: string | undefined;
}) {
  const format = formatLabel(evidence.mediaType);
  const icon =
    format === "HTTP exchange"
      ? "api"
      : format === "JSON"
        ? "source"
        : format === "Text" || format === "Markdown"
          ? "docs"
          : "document-code";
  return (
    <div className="issues-evidence-name">
      <span className="issues-file-icon" data-kind={icon}>
        <Icon name={icon} size={18} />
      </span>
      <div>
        <strong>{label}</strong>
        <p className="ui-caption">
          <span title={evidence.mediaType}>
            {format.includes("/") ? "File" : format}
          </span>{" "}
          · {formatBytes(evidence.sizeBytes)}
          {caption && ` · ${caption}`}
        </p>
      </div>
    </div>
  );
}
function AvailableEvidence({
  evidence,
  scope,
  label,
  caption,
  identifier,
  snippet,
}: {
  evidence: Evidence;
  scope: ArtifactArchiveScope;
  identifier: string;
  snippet: boolean;
  label: string;
  caption?: string | undefined;
}) {
  const api = usePublicAPI();
  const client = scopedArtifactAPI(api, scope);
  const cache = useQueryClient();
  const [expanded, setExpanded] = useState(false);
  const [requested, setRequested] = useState(snippet);
  const [open, setOpen] = useState(snippet);
  const [explicit, setExplicit] = useState(false);
  const key = artifactScopeKeys(scope).metadata(
    evidence.ref.namespace,
    evidence.ref.name,
    evidence.ref.revision,
  );
  const metadata = useQuery({
    queryKey: key,
    queryFn: ({ signal }) => client.metadata({ ...evidence.ref, signal }),
    enabled: requested,
    retry: false,
  });
  const download = useMutation({
    mutationFn: async () => {
      const exact = await cache.fetchQuery({
        queryKey: key,
        queryFn: () => client.metadata(evidence.ref),
      });
      return client.download(exact);
    },
    onSuccess: (downloaded) => saveBlob(downloaded.blob, downloaded.filename),
  });
  const data = metadata.data;
  const inline =
    data !== undefined &&
    canShowEvidenceSnippet({
      ...evidence,
      mediaType: data.mediaType,
      sizeBytes: data.size,
    });
  return (
    <>
      <div className="issues-evidence-toolbar">
        <EvidenceName evidence={evidence} label={label} caption={caption} />
        <div className="issues-evidence-actions">
          <Button
            size="xs"
            icon={<Icon name={open ? "chevron-up" : "eye"} size={15} />}
            aria-expanded={open}
            onClick={() => {
              setRequested(true);
              setExplicit(true);
              setOpen((value) => !value);
            }}
          >
            {open ? "Hide preview" : "Preview"}
          </Button>
          {open && data && canPreviewArtifact(data) && (explicit || inline) && (
            <IconButton
              size="xs"
              variant="ghost"
              label="Expand preview"
              aria-haspopup="dialog"
              icon={<Icon name="expand" size={17} />}
              onClick={() => setExpanded(true)}
            />
          )}
          <span className="issues-evidence-copy">
            <IdChip value={identifier} label="artifact identifier" />
          </span>
          <IconButton
            size="xs"
            variant="ghost"
            label={`Download ${label}`}
            icon={<Icon name="download" size={14} />}
            disabled={download.isPending}
            onClick={() => download.mutate()}
          />
        </div>
      </div>
      {download.error === null ? null : <ErrorNotice error={download.error} />}
      {!open ? null : (
        <EvidenceReader
          expanded={expanded}
          title={label}
          caption={`${formatLabel(evidence.mediaType)} · ${formatBytes(evidence.sizeBytes)}`}
          close={() => setExpanded(false)}
        >
          {metadata.error !== null ? (
            <>
              <ErrorNotice error={metadata.error} />
              <Button size="xs" onClick={() => void metadata.refetch()}>
                Retry
              </Button>
            </>
          ) : data === undefined ? (
            <p className="ui-caption" role="status">
              Loading evidence…
            </p>
          ) : (
            <ArtifactPreviewPanel
              result
              compact={snippet && inline}
              archiveScope={scope}
              metadata={data}
              loadPreview={(signal) => client.preview(data, signal)}
              loadOnMountKey={
                snippet && !explicit && !inline
                  ? undefined
                  : [...key, "finding-preview"]
              }
              unavailableCopy="This evidence cannot be previewed here. Download the exact revision to inspect it."
            />
          )}
        </EvidenceReader>
      )}
    </>
  );
}
