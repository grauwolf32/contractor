import {
  HTTP_EXCHANGE_MEDIA_TYPE,
  ENGAGEMENT_MEDIA_TYPE,
  type ArtifactMetadata,
} from "../../api/artifacts";
import { sitemapFormatLabel, workflowFormats } from "../workflows/formats";
import { SKILL_ARCHIVE_MEDIA_TYPE } from "./artifact-file";
import { formatBytes } from "../../app/format";

/**
 * What a material is for, read from where it is stored and its format
 * (coverage map: "Namespaces read as kinds"). The kind only groups and labels
 * materials; it never claims more about the content than its namespace or
 * media type says. Overview, timeline and Materials use the same base kinds.
 * The Materials list additionally groups saved HTTP exchanges on each page.
 */
export type MaterialKind =
  "source" | "api" | "engagement" | "architecture" | "docs" | "diffs" | "other";

/** Display order of the kind groups. */
export const MATERIAL_KIND_ORDER: readonly MaterialKind[] = [
  "source",
  "api",
  "engagement",
  "architecture",
  "docs",
  "diffs",
  "other",
];

export const MATERIAL_KIND_LABELS: Readonly<Record<MaterialKind, string>> = {
  source: "Source code",
  api: "API spec",
  engagement: "Engagement",
  architecture: "Architecture",
  docs: "Docs",
  diffs: "Diffs",
  other: "Other",
};

// The namespaces the "Add material" kinds suggest.
const NAMESPACE_KINDS: Readonly<Record<string, MaterialKind>> = {
  sources: "source",
  openapi: "api",
  engagement: "engagement",
  likec4: "architecture",
  docs: "docs",
  diffs: "diffs",
};

// Formats that name their purpose. Generic formats (ZIP, YAML, JSON, text)
// say nothing about what a file is for, so they fall through to Other.
const MEDIA_TYPE_KINDS: Readonly<Record<string, MaterialKind>> = {
  [ENGAGEMENT_MEDIA_TYPE]: "engagement",
  "application/vnd.oai.openapi": "api",
  "application/vnd.oai.openapi+json": "api",
  "application/vnd.oai.openapi+yaml": "api",
  "text/vnd.likec4": "architecture",
  "text/markdown": "docs",
  "text/x-markdown": "docs",
  "application/pdf": "docs",
  "text/x-diff": "diffs",
};

type KindSource = Pick<ArtifactMetadata, "artifact" | "mediaType"> & {
  gitSource?: ArtifactMetadata["gitSource"];
};

/**
 * The kind of a material: a Git import is source code; otherwise its
 * namespace decides, then a format that names its purpose; anything else is
 * Other.
 */
export function materialKindOf(item: KindSource): MaterialKind {
  if (item.gitSource !== undefined) return "source";
  const namespace = item.artifact.namespace;
  if (Object.hasOwn(NAMESPACE_KINDS, namespace))
    return NAMESPACE_KINDS[namespace]!;
  return Object.hasOwn(MEDIA_TYPE_KINDS, item.mediaType)
    ? MEDIA_TYPE_KINDS[item.mediaType]!
    : "other";
}

/** "Source code", "API spec", …; a Skill package in the skills namespace. */
export function materialKindLabel(item: KindSource): string {
  if (item.mediaType === ENGAGEMENT_MEDIA_TYPE) return "Engagement";
  const sitemap = sitemapFormatLabel(item.mediaType);
  if (sitemap) return sitemap;
  if (item.mediaType === HTTP_EXCHANGE_MEDIA_TYPE) return "HTTP exchange";
  if (
    item.artifact.namespace === "skills" &&
    item.mediaType === SKILL_ARCHIVE_MEDIA_TYPE
  )
    return "Skill package";
  return MATERIAL_KIND_LABELS[materialKindOf(item)];
}

/** Display groups on one library page. Upload choices and server ranks stay fixed. */
export type MaterialGroupKind = MaterialKind | "http";
export const MATERIAL_GROUP_ORDER: readonly MaterialGroupKind[] =
  MATERIAL_KIND_ORDER.flatMap<MaterialGroupKind>((kind) =>
    kind === "other" ? ["http", "other"] : [kind],
  );
export const MATERIAL_GROUP_LABELS: Record<MaterialGroupKind, string> = {
  ...MATERIAL_KIND_LABELS,
  http: "HTTP exchanges",
};

function materialGroupOf(item: KindSource): MaterialGroupKind {
  return item.mediaType === HTTP_EXCHANGE_MEDIA_TYPE
    ? "http"
    : materialKindOf(item);
}

export interface MaterialGroup<T = ArtifactMetadata> {
  kind: MaterialGroupKind;
  label: string;
  items: T[];
}

/** Keep the filtered page's sort order inside each group. */
export function groupMaterialsByKind<T extends KindSource>(
  items: readonly T[],
): MaterialGroup<T>[] {
  const groups = new Map<MaterialGroupKind, T[]>();
  for (const item of items) {
    const kind = materialGroupOf(item);
    const group = groups.get(kind);
    if (group === undefined) groups.set(kind, [item]);
    else group.push(item);
  }
  return MATERIAL_GROUP_ORDER.flatMap((kind) => {
    const group = groups.get(kind);
    return group === undefined
      ? []
      : [{ kind, label: MATERIAL_GROUP_LABELS[kind], items: group }];
  });
}

/** Short format name ("ZIP", "Markdown"), else the media type itself. */
export function formatLabel(mediaType: string): string {
  if (mediaType === ENGAGEMENT_MEDIA_TYPE) return "Engagement";
  if (mediaType === HTTP_EXCHANGE_MEDIA_TYPE) return "HTTP exchange";
  if (MEDIA_TYPE_KINDS[mediaType] === "api") return "OpenAPI";
  const sitemap = sitemapFormatLabel(mediaType);
  if (sitemap) return sitemap;
  if (mediaType.endsWith("+json")) return "JSON";
  if (mediaType.endsWith("+yaml")) return "YAML";
  return Object.hasOwn(workflowFormats, mediaType)
    ? workflowFormats[mediaType]!
    : mediaType;
}

/** "ZIP · 68.7 KiB": the readable format and size of one revision. */
export function materialFormat(
  item: Pick<ArtifactMetadata, "mediaType" | "size">,
): string {
  return `${formatLabel(item.mediaType)} · ${formatBytes(item.size)}`;
}

/** One way to add a material, offered by the "Add material" sheet. */
export interface MaterialUploadKind {
  id: MaterialKind;
  label: string;
  description: string;
  /** Suggested, editable namespace and media type of the new material. */
  namespace: string;
  mediaType: string;
}

/**
 * Upload kinds of the "Add material" sheet. The kind only suggests a
 * namespace and media type; both stay editable in the upload form.
 */
export const MATERIAL_UPLOAD_KINDS: readonly MaterialUploadKind[] = [
  {
    id: "source",
    label: "Source code ZIP",
    description: "A ZIP archive of the code to check",
    namespace: "sources",
    mediaType: "application/zip",
  },
  {
    id: "api",
    label: "OpenAPI",
    description: "API spec in YAML or JSON",
    namespace: "openapi",
    mediaType: "application/yaml",
  },
  {
    id: "engagement",
    label: "Engagement",
    description: "HTTP egress, identities and optional traffic limits",
    namespace: "engagement",
    mediaType: ENGAGEMENT_MEDIA_TYPE,
  },
  {
    id: "architecture",
    label: "LikeC4",
    description: "Architecture model and views",
    namespace: "likec4",
    mediaType: "text/vnd.likec4",
  },
  {
    id: "docs",
    label: "Docs",
    description: "Markdown, text or PDF documentation",
    namespace: "docs",
    mediaType: "text/markdown",
  },
  {
    id: "diffs",
    label: "Diffs",
    description: "Unified patches for review",
    namespace: "diffs",
    mediaType: "text/x-diff",
  },
  {
    id: "other",
    label: "Other",
    description: "Any file, with a namespace and media type you choose",
    namespace: "artifacts",
    mediaType: "application/octet-stream",
  },
];
