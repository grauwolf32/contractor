import { parseDocument } from "yaml";
import {
  ARTIFACT_NAME_PATTERN,
  ARTIFACT_REVISION_PATTERN,
  MAXIMUM_PREVIEW_BYTES,
} from "../../../api/artifacts";
import { DIGEST } from "../../../api/contract";
import { sourceLines } from "../source-lines";

interface Location {
  file: string;
  startLine: number;
  endLine: number;
  digest: string;
}
interface TraceCodeEvidenceDocument {
  schema: "contractor.trace-finding-evidence.v1";
  source: Location & {
    artifact: { namespace: string; name: string; revision: string };
  };
  workspace: Location & {
    snippetStartLine: number;
    snippetEndLine: number;
    text: string;
  };
  requestDigest: string;
}

interface ArchiveCodeEvidenceDocument {
  schema: "contractor.code-evidence.v1";
  source: Omit<Location, "digest"> & {
    artifact: { namespace: string; name: string; revision: string };
  };
  text: string;
  origin: "pinned-source";
  selectionDigest: string;
}
export type CodeEvidenceDocument =
  TraceCodeEvidenceDocument | ArchiveCodeEvidenceDocument;

function exactArtifact(value: unknown): boolean {
  return (
    object(value) &&
    keys(value, ["namespace", "name", "revision"]) &&
    typeof value.namespace === "string" &&
    ARTIFACT_NAME_PATTERN.test(value.namespace) &&
    typeof value.name === "string" &&
    ARTIFACT_NAME_PATTERN.test(value.name) &&
    typeof value.revision === "string" &&
    ARTIFACT_REVISION_PATTERN.test(value.revision)
  );
}
function snippet(text: unknown, start: number, end: number): boolean {
  return (
    end >= start &&
    end - start < 400 &&
    typeof text === "string" &&
    new TextEncoder().encode(text).length <= 128 * 1024 &&
    sourceLines(text, 400)?.length === end - start + 1
  );
}

function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
function keys(value: Record<string, unknown>, names: string[]) {
  return (
    Object.keys(value).length === names.length &&
    names.every((name) => Object.hasOwn(value, name))
  );
}
function line(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 1;
}
function location(value: unknown): value is Location & Record<string, unknown> {
  return (
    object(value) &&
    typeof value.file === "string" &&
    value.file.length > 0 &&
    line(value.startLine) &&
    line(value.endLine) &&
    value.startLine <= value.endLine &&
    typeof value.digest === "string" &&
    DIGEST.test(value.digest)
  );
}

/** Display admission only. Runtime owns source validation and coordinate translation (FND-R231). */
export function parseCodeEvidence(
  source: string,
): CodeEvidenceDocument | undefined {
  if (new TextEncoder().encode(source).length > MAXIMUM_PREVIEW_BYTES)
    return undefined;
  try {
    const value: unknown = JSON.parse(source);
    if (
      parseDocument(source, { uniqueKeys: true, prettyErrors: false }).errors
        .length
    )
      return undefined;
    if (object(value) && value.schema === "contractor.code-evidence.v1") {
      const selected = value.source;
      if (
        !keys(value, [
          "schema",
          "source",
          "text",
          "origin",
          "selectionDigest",
        ]) ||
        value.origin !== "pinned-source" ||
        typeof value.selectionDigest !== "string" ||
        !DIGEST.test(value.selectionDigest) ||
        !object(selected) ||
        !keys(selected, ["artifact", "file", "startLine", "endLine"]) ||
        !exactArtifact(selected.artifact) ||
        typeof selected.file !== "string" ||
        !selected.file ||
        !line(selected.startLine) ||
        !line(selected.endLine) ||
        !snippet(value.text, selected.startLine, selected.endLine)
      )
        return undefined;
      return value as unknown as ArchiveCodeEvidenceDocument;
    }
    if (
      !object(value) ||
      !keys(value, ["schema", "source", "workspace", "requestDigest"]) ||
      value.schema !== "contractor.trace-finding-evidence.v1" ||
      typeof value.requestDigest !== "string" ||
      !DIGEST.test(value.requestDigest) ||
      !location(value.source) ||
      !location(value.workspace)
    )
      return undefined;
    const original = value.source,
      workspace = value.workspace;
    if (
      !keys(original, ["file", "startLine", "endLine", "digest", "artifact"]) ||
      !keys(workspace, [
        "file",
        "startLine",
        "endLine",
        "digest",
        "snippetStartLine",
        "snippetEndLine",
        "text",
      ])
    )
      return undefined;
    const artifact = original.artifact;
    if (!exactArtifact(artifact)) return undefined;
    // LIM-FND-55: present only a complete bounded snippet with coherent saved coordinates.
    if (
      !line(workspace.snippetStartLine) ||
      !line(workspace.snippetEndLine) ||
      workspace.snippetStartLine > workspace.startLine ||
      workspace.endLine > workspace.snippetEndLine ||
      !snippet(
        workspace.text,
        workspace.snippetStartLine,
        workspace.snippetEndLine,
      )
    )
      return undefined;
    return value as unknown as CodeEvidenceDocument;
  } catch {
    return undefined;
  }
}
