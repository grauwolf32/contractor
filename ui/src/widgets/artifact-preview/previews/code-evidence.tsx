import { useMemo } from "react";
import { TechnicalDetails } from "../../../ui";
import { SourcePreview } from "../source-preview";
import type { CodeEvidenceDocument } from "./code-evidence-document";
import { highlightCode } from "./code-highlight";
import "./code-evidence.css";

function coordinates(location: { startLine: number; endLine: number }) {
  return location.startLine === location.endLine
    ? `Line ${location.startLine}`
    : `Lines ${location.startLine}–${location.endLine}`;
}

export default function CodeEvidencePreview({
  document,
}: {
  document: CodeEvidenceDocument;
}) {
  const source = document.source;
  const trace = document.schema === "contractor.trace-finding-evidence.v1";
  const workspace = trace
    ? document.workspace
    : {
        ...source,
        text: document.text,
        snippetStartLine: source.startLine,
        snippetEndLine: source.endLine,
      };
  const highlighted = useMemo(
    () => highlightCode(workspace.text, workspace.file),
    [workspace.text, workspace.file],
  );
  const artifact = source.artifact;
  return (
    <section className="code-evidence" aria-label="Code evidence">
      <header className="code-evidence-heading">
        <strong>
          <code>{workspace.file}</code>
        </strong>
        <span className="ui-caption">
          {coordinates(workspace)} selected ·{" "}
          {trace ? "saved workspace" : "pinned source archive"}
        </span>
      </header>
      <div className="code-evidence-origin">
        <span className="ui-caption">Original source</span>
        <code>{source.file}</code>
        <span>{coordinates(source)}</span>
      </div>
      <SourcePreview
        source={workspace.text}
        startLine={workspace.snippetStartLine}
        selection={workspace}
        highlightedLines={highlighted}
        label="Saved code"
      />
      <p className="ui-caption">
        {trace
          ? "The saved workspace can include annotations. Original source coordinates are shown separately."
          : "Saved code from the exact selected archive; this source revision does not identify a live deployment."}
      </p>
      <TechnicalDetails>
        <dl className="code-evidence-details">
          <dt>Original material</dt>
          <dd>
            <code>
              {artifact.namespace}/{artifact.name}@{artifact.revision}
            </code>
          </dd>
          {trace && (
            <>
              <dt>Original file digest</dt>
              <dd>
                <code>{document.source.digest}</code>
              </dd>
              <dt>Workspace file digest</dt>
              <dd>
                <code>{document.workspace.digest}</code>
              </dd>
            </>
          )}
        </dl>
      </TechnicalDetails>
    </section>
  );
}
