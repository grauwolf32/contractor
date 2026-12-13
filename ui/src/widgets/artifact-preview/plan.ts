import { isRecord } from "../../api/json-guards";
import type { RetainedEvidence } from "./previews/retained-evidence-document";
import { readScanReport } from "../scan-reports/registry";
import type {
  CheckResultItem,
  AuditProposals,
  AuthoredConclusion,
} from "../../modules/checks/results";
import {
  HTTP_EXCHANGE_MEDIA_TYPE,
  SITEMAP_MEDIA_TYPE,
  SITEMAP_CONTEXT_MEDIA_TYPE,
  ENGAGEMENT_MEDIA_TYPE,
} from "../../api/artifacts";
import type { SitemapContextSummary } from "./previews/sitemap-context-document";
import type { SitemapDocument } from "./previews/sitemap-document";
import type { EngagementDocument } from "./previews/engagement-document";
import type { CodeEvidenceDocument } from "./previews/code-evidence-document";
import { AUTOMATIC_DOCUMENT_BYTES } from "../../app/document-limits";
import {
  parseHTTPExchange,
  type HTTPExchangeDocument,
} from "../../api/http-exchange";

import type { EvidenceNote } from "./previews/evidence-note-document";

export type ArtifactPreviewPlan =
  | { kind: "evidence-note"; note: EvidenceNote }
  | { kind: "source" }
  | { kind: "result-fields"; value: Record<string, unknown> | unknown[] }
  | {
      kind: "scan-report";
      report: NonNullable<ReturnType<typeof readScanReport>>;
    }
  | { kind: "audit-proposals"; document: AuditProposals }
  | { kind: "audit-conclusions"; items: AuthoredConclusion[] }
  | { kind: "invalid-audit-output" }
  | { kind: "retained-evidence"; document: RetainedEvidence }
  | { kind: "invalid-retained-evidence" }
  | { kind: "code-evidence"; document: CodeEvidenceDocument }
  | { kind: "invalid-code-evidence" }
  | { kind: "check-result"; items: CheckResultItem[] }
  | { kind: "invalid-check-result" }
  | { kind: "diff" }
  | { kind: "markdown" }
  | { kind: "likec4" }
  | { kind: "http"; document: HTTPExchangeDocument }
  | { kind: "invalid-http" }
  | { kind: "sitemap"; document: SitemapDocument }
  | { kind: "invalid-sitemap" }
  | { kind: "sitemap-context"; summary: SitemapContextSummary }
  | { kind: "invalid-sitemap-context" }
  | { kind: "engagement"; document: EngagementDocument }
  | { kind: "invalid-engagement" }
  | { kind: "openapi"; document: Record<string, unknown> }
  | { kind: "openapi-on-request" };

// LIM-UI-17: a larger OpenAPI document opens on Source and is parsed and
// rendered only when asked for, because Scalar renders every operation of an
// untagged document at once and holds the page for seconds at 1 MiB.
const MAXIMUM_AUTOMATIC_OPENAPI_BYTES = AUTOMATIC_DOCUMENT_BYTES;
export const AUTOMATIC_OPENAPI_LIMIT_LABEL = `${MAXIMUM_AUTOMATIC_OPENAPI_BYTES / 1024} KiB`;

const OPENAPI_MEDIA_TYPES = new Set([
  "application/json",
  "application/vnd.oai.openapi",
  "application/vnd.oai.openapi+json",
  "application/vnd.oai.openapi+yaml",
  "application/x-yaml",
  "application/yaml",
  "text/yaml",
]);

export async function createArtifactPreviewPlan(
  mediaType: string,
  source: string,
  result = false,
): Promise<ArtifactPreviewPlan> {
  if (mediaType === SITEMAP_CONTEXT_MEDIA_TYPE) {
    const { parseSitemapContext } =
      await import("./previews/sitemap-context-document");
    const summary = parseSitemapContext(source);
    return summary === undefined
      ? { kind: "invalid-sitemap-context" }
      : { kind: "sitemap-context", summary };
  }
  const declared =
    mediaType === "application/vnd.contractor.finding-candidates+json"
      ? "candidates"
      : mediaType === "application/vnd.contractor.finding-evidence+json"
        ? "scanner"
        : undefined;
  if (
    mediaType === "application/json" ||
    declared ||
    (result &&
      mediaType.endsWith("+json") &&
      ![
        HTTP_EXCHANGE_MEDIA_TYPE,
        SITEMAP_MEDIA_TYPE,
        ENGAGEMENT_MEDIA_TYPE,
      ].includes(mediaType))
  ) {
    try {
      const value: unknown = JSON.parse(source);
      const schema =
        isRecord(value) && typeof value.schema === "string" ? value.schema : "";
      const memory =
        isRecord(value) &&
        typeof value.schemaVersion === "string" &&
        value.schemaVersion.startsWith("contractor.memory-snapshot/");
      const retained =
        declared ??
        (memory
          ? "memory"
          : schema.startsWith("contractor.finding.candidates.")
            ? "candidates"
            : schema.startsWith("contractor.finding.scanner-evidence.")
              ? "scanner"
              : undefined);
      if (
        [
          "contractor.audit.evidence.",
          "contractor.audit.hypothesis.",
          "contractor.audit.finding-proposal.",
        ].some((prefix) => schema.startsWith(prefix))
      ) {
        const { readEvidenceNote } =
          await import("./previews/evidence-note-document");
        const note = readEvidenceNote(value);
        return note
          ? { kind: "evidence-note", note }
          : { kind: "invalid-retained-evidence" };
      }
      if (retained) {
        const { readRetainedEvidence } =
          await import("./previews/retained-evidence-document");
        const document = readRetainedEvidence(retained, value, source);
        return document
          ? { kind: "retained-evidence", document }
          : { kind: "invalid-retained-evidence" };
      }
      if (
        schema.startsWith("contractor.audit.conclusions.") ||
        schema.startsWith("contractor.audit.proposals.")
      ) {
        const { readAuditDocument } =
          await import("../../modules/checks/results");
        try {
          if (schema.startsWith("contractor.audit.proposals."))
            return {
              kind: "audit-proposals",
              document: readAuditDocument(source, "proposals", value),
            };
          return {
            kind: "audit-conclusions",
            items: readAuditDocument(source, "conclusions", value).items,
          };
        } catch {
          return { kind: "invalid-audit-output" };
        }
      }
      if (schema.startsWith("contractor.audit.result.")) {
        if (schema !== "contractor.audit.result.v1")
          return { kind: "invalid-check-result" };
        const { readAuditDocument } =
          await import("../../modules/checks/results");
        try {
          return {
            kind: "check-result",
            items: readAuditDocument(source, "result", value).items,
          };
        } catch {
          return { kind: "invalid-check-result" };
        }
      }
      if (
        schema.startsWith("contractor.trace-finding-evidence.") ||
        schema.startsWith("contractor.code-evidence.")
      ) {
        const { parseCodeEvidence } =
          await import("./previews/code-evidence-document");
        const document = parseCodeEvidence(source);
        return document === undefined
          ? { kind: "invalid-code-evidence" }
          : { kind: "code-evidence", document };
      }
      const report = readScanReport(value);
      if (report) return { kind: "scan-report", report };
      if (
        isRecord(value) &&
        typeof value.tool === "string" &&
        value.tool.startsWith("scan_") &&
        "schemaVersion" in value
      )
        return { kind: "source" };
      if (result && (Array.isArray(value) || isRecord(value))) {
        if (
          isRecord(value) &&
          (typeof value.openapi === "string" ||
            typeof value.swagger === "string")
        ) {
          const { declaresOpenApi } =
            await import("./previews/openapi-document");
          if (!declaresOpenApi(source)) return { kind: "result-fields", value };
        } else return { kind: "result-fields", value };
      }
    } catch {
      if (declared) return { kind: "invalid-retained-evidence" };
      // Undeclared malformed JSON stays available as ordinary source text.
    }
  }
  if (mediaType === ENGAGEMENT_MEDIA_TYPE) {
    const { parseEngagementDocument } =
      await import("./previews/engagement-document");
    const document = parseEngagementDocument(source);
    return document === undefined
      ? { kind: "invalid-engagement" }
      : { kind: "engagement", document };
  }
  if (mediaType === SITEMAP_MEDIA_TYPE) {
    const { parseSitemapDocument } =
      await import("./previews/sitemap-document");
    const document = parseSitemapDocument(source);
    return document === undefined
      ? { kind: "invalid-sitemap" }
      : { kind: "sitemap", document };
  }
  if (mediaType === HTTP_EXCHANGE_MEDIA_TYPE) {
    const document = parseHTTPExchange(source);
    return document === undefined
      ? { kind: "invalid-http" }
      : { kind: "http", document };
  }
  if (mediaType === "text/x-diff") {
    return { kind: "diff" };
  }
  if (mediaType === "text/markdown" || mediaType === "text/x-markdown") {
    return { kind: "markdown" };
  }
  if (mediaType === "text/vnd.likec4") {
    return { kind: "likec4" };
  }
  if (!OPENAPI_MEDIA_TYPES.has(mediaType)) {
    return { kind: "source" };
  }

  const { declaresOpenApi, parseOpenApiDocument } =
    await import("./previews/openapi-document");
  if (
    new TextEncoder().encode(source).byteLength >
    MAXIMUM_AUTOMATIC_OPENAPI_BYTES
  ) {
    return declaresOpenApi(source)
      ? { kind: "openapi-on-request" }
      : { kind: "source" };
  }
  const document = parseOpenApiDocument(source);
  return document === undefined
    ? { kind: "source" }
    : { kind: "openapi", document };
}
