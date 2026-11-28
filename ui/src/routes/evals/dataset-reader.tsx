import { useLayoutEffect, useRef } from "react";
import { Link } from "react-router";
import type { EvalCase, EvalDataset } from "../../api/evals";
import { Icon } from "../../app/icon";
import { QueryView } from "../../app/query-view";
import { ButtonLink } from "../../ui";
import { readerURL } from "./links";
import { useEvalCases } from "./queries";

function caseTitle(id: string) {
  const label = id.replace(/[-_]+/g, " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}
function CaseReader({ item }: { item: EvalCase }) {
  return (
    <article className="ds-reader" aria-label="Selected case">
      <div>
        <span className="ds-kind">
          <Icon name="evals" size={15} />
          {item.task.kind}
        </span>
        <h2
          className="ds-reader-title"
          tabIndex={-1}
          id="case-title"
          title={item.id}
        >
          {caseTitle(item.id)}
        </h2>
      </div>
      <section className="ds-objective">
        <h3>Objective</h3>
        <p>{item.task.objective}</p>
      </section>
      <section className="ds-inputs">
        <h3 className="ds-section-label">
          Input materials <small>{Object.keys(item.inputs).length}</small>
        </h3>
        {Object.entries(item.inputs).length ? (
          <ul className="ds-files">
            {Object.entries(item.inputs).map(([role, file]) => (
              <li key={role}>
                <span className="ds-file-icon">
                  <Icon
                    name={
                      file.mediaType === "application/json" ? "api" : "docs"
                    }
                    size={18}
                  />
                </span>
                <span className="ds-file-name">
                  <strong className="ds-io-name">{file.name}</strong>
                  <span>
                    {role} · {file.namespace}
                  </span>
                </span>
                <code title={file.revision}>{file.revision}</code>
              </li>
            ))}
          </ul>
        ) : (
          <p className="ds-muted">No input materials.</p>
        )}
      </section>
      <section className="ds-outputs">
        <h3 className="ds-section-label">
          Expected outputs <small>{Object.keys(item.outputs).length}</small>
        </h3>
        {Object.entries(item.outputs).length ? (
          <ul>
            {Object.entries(item.outputs).map(([role, output]) => (
              <li key={role}>
                <Icon name="reports" size={16} />
                <strong>{role}</strong>
                <span>{output.mediaTypes.join(", ")}</span>
                <small>{output.required ? "Required" : "Optional"}</small>
              </li>
            ))}
          </ul>
        ) : (
          <p className="ds-muted">No expected outputs.</p>
        )}
      </section>
      {item.requires.length || Object.keys(item.task.parameters).length ? (
        <details className="ds-extra">
          <summary>Case parameters</summary>
          {item.requires.length > 0 && <p>{item.requires.join(", ")}</p>}
          {Object.entries(item.task.parameters).map(([k, v]) => (
            <p key={k}>
              <code>{k}</code> · {v}
            </p>
          ))}
        </details>
      ) : null}
    </article>
  );
}

export function DatasetReader({
  meta,
  workspace,
  caseId,
}: {
  meta: EvalDataset;
  workspace: string;
  caseId: string | null;
}) {
  const cases = useEvalCases(meta.projectId, meta.datasetId, meta.revision);
  const item = caseId
    ? cases.data?.find((c) => c.id === caseId)
    : cases.data?.[0];
  const position = useRef<{ id: string; y: number } | null>(null);
  const lastCase = useRef<string | null>(null);
  const loaded = cases.data !== undefined;
  useLayoutEffect(() => {
    if (!window.matchMedia?.("(max-width: 820px)").matches || !loaded) return;
    if (caseId) {
      window.scrollTo(0, 0);
      document.getElementById("case-title")?.focus({ preventScroll: true });
    } else if (lastCase.current) {
      const row = document.getElementById("row-" + lastCase.current);
      row?.focus({ preventScroll: true });
      if (position.current?.id === lastCase.current)
        window.scrollTo(0, position.current.y);
      else row?.scrollIntoView({ block: "nearest" });
    }
    lastCase.current = caseId;
  }, [loaded, caseId]);
  return (
    <>
      <section className="ds-revision" aria-label="Dataset revision">
        <span className="ds-revision-mark">
          <Icon name="artifacts" size={26} />
        </span>
        <div className="ds-revision-copy">
          <h2>{meta.name}</h2>
          <div className="ds-meta">
            <code title="Immutable revision">
              <Icon name="lock" size={12} />
              {meta.revision}
            </code>
            <span>
              {meta.caseCount} {meta.caseCount === 1 ? "case" : "cases"}
            </span>
            <span>{workspace}</span>
          </div>
        </div>
        <ButtonLink
          variant="primary"
          to={
            "/evals/new?" +
            new URLSearchParams({
              project: meta.projectId,
              dataset: meta.datasetId,
              revision: meta.revision,
            })
          }
        >
          Use revision <Icon name="arrow-right" size={15} />
        </ButtonLink>
      </section>
      <QueryView
        query={cases}
        errorHint={() => <Link to={readerURL(meta)}>Back to cases</Link>}
        loading={<p role="status">Loading cases…</p>}
      >
        {(rows) => (
          <div className="ds-split" data-view={caseId ? "reader" : "list"}>
            <nav className="ds-case-list" aria-label="Dataset cases">
              <div className="ds-list-heading">
                <h2>Cases</h2>
                <span>{rows.length}</span>
              </div>
              {rows.map((c) => (
                <Link
                  key={c.id}
                  title={c.id}
                  id={"row-" + c.id}
                  className="ds-case-row"
                  to={readerURL(meta, c.id)}
                  aria-current={item?.id === c.id ? "true" : undefined}
                  onClick={(e) => {
                    if (
                      !caseId &&
                      !e.metaKey &&
                      !e.ctrlKey &&
                      !e.shiftKey &&
                      !e.altKey
                    )
                      position.current = { id: c.id, y: window.scrollY };
                  }}
                >
                  <span>
                    <strong className="ds-case-title">{caseTitle(c.id)}</strong>
                    <small className="ds-case-meta">
                      {c.task.kind} · {Object.keys(c.inputs).length}{" "}
                      {Object.keys(c.inputs).length === 1 ? "input" : "inputs"}
                    </small>
                  </span>
                  <Icon name="chevron-right" size={16} />
                </Link>
              ))}
            </nav>
            <div className="ds-detail">
              <Link className="ds-back ds-mobile-back" to={readerURL(meta)}>
                <Icon name="arrow-left" size={15} />
                Back to cases
              </Link>
              {item ? (
                <CaseReader item={item} />
              ) : (
                <div className="ds-reader">
                  <p role="status">
                    {rows.length
                      ? "This case is unavailable in this revision."
                      : "No visible cases in this revision."}
                  </p>
                  <Link to={readerURL(meta)}>Show cases</Link>
                </div>
              )}
            </div>
          </div>
        )}
      </QueryView>
    </>
  );
}
