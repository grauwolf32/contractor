import { Link, useNavigate, useSearchParams } from "react-router";
import { Icon } from "../../app/icon";
import { useDocumentTitle } from "../../app/document-title";
import { QueryView } from "../../app/query-view";
import { ButtonLink, EmptyState, Field } from "../../ui";
import { DatasetAuthor } from "./dataset-author";
import { DatasetReader } from "./dataset-reader";
import { useEvalDatasets, useEvalProjects } from "./queries";
import { readerURL } from "./links";
import "./datasets.css";

export function EvalDatasetsRoute() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const projectId = params.get("project") ?? "";
  const dataset = params.get("dataset");
  const revision = params.get("revision");
  const caseId = params.get("case");
  const view = params.get("view");
  const writing =
    Boolean(projectId) && (view === "create" || view === "import");
  const reading = Boolean(projectId && dataset && revision);
  const projects = useEvalProjects();
  const datasets = useEvalDatasets(projectId);
  const workspace =
    projects.data?.find((p) => p.projectId === projectId)?.name ?? projectId;
  const library =
    "/evals/datasets" +
    (projectId ? "?" + new URLSearchParams({ project: projectId }) : "");
  function path(view: string | null) {
    const next = new URLSearchParams(params);
    if (view) next.set("view", view);
    else next.delete("view");
    return "/evals/datasets?" + next;
  }
  useDocumentTitle(
    writing
      ? view === "import"
        ? "Import dataset"
        : "Create dataset"
      : "Evaluation datasets",
  );
  if (writing)
    return (
      <div className="ds-workspace ds-writing">
        <Link className="ds-back" to={path(null)}>
          <Icon name="arrow-left" size={15} />
          Back to datasets
        </Link>
        <DatasetAuthor
          key={JSON.stringify([projectId, view])}
          projectId={projectId}
          mode={view}
          onCancel={() => void navigate(path(null))}
          onSaved={(meta) => void navigate(readerURL(meta), { replace: true })}
        />
      </div>
    );
  return (
    <div className="ds-workspace" data-reading={Boolean(reading && caseId)}>
      <header className="ds-header">
        <div>
          <div className="ds-crumb">
            <Link to="/evals">Evals</Link>
            <Icon name="chevron-right" size={12} />
            {reading ? (
              <Link to={library}>Datasets</Link>
            ) : (
              <span>{workspace || "Evaluation workspaces"}</span>
            )}
          </div>
          <h1>Datasets</h1>
        </div>
        {projectId && (
          <div className="ds-actions">
            <ButtonLink
              size="sm"
              icon={<Icon name="upload" size={15} />}
              to={path("import")}
            >
              Import JSON
            </ButtonLink>
            <ButtonLink
              size="sm"
              variant={reading ? "secondary" : "primary"}
              icon={<Icon name="plus" size={15} />}
              to={path("create")}
            >
              Create dataset
            </ButtonLink>
          </div>
        )}
      </header>
      {!reading && (
        <div className="ds-owner">
          <QueryView query={projects}>
            {(owners) => (
              <Field label="Evaluation workspace">
                {(control) => (
                  <select
                    {...control}
                    value={projectId}
                    onChange={(e) =>
                      void navigate(
                        e.target.value
                          ? "/evals/datasets?" +
                              new URLSearchParams({ project: e.target.value })
                          : "/evals/datasets",
                      )
                    }
                  >
                    <option value="">Choose a workspace</option>
                    {owners
                      .filter(
                        (p) =>
                          p.lifecycle === "active" || p.projectId === projectId,
                      )
                      .map((p) => (
                        <option key={p.projectId} value={p.projectId}>
                          {p.name}
                        </option>
                      ))}
                  </select>
                )}
              </Field>
            )}
          </QueryView>
          <ButtonLink
            size="sm"
            to={
              projectId
                ? "/evals/workspaces/" + encodeURIComponent(projectId)
                : "/evals/workspaces"
            }
          >
            {projectId ? "Manage workspace" : "Workspaces"}
          </ButtonLink>
          <ButtonLink
            size="sm"
            to={
              projectId
                ? "/evals/new?" + new URLSearchParams({ project: projectId })
                : "/evals/new"
            }
          >
            New experiment
          </ButtonLink>
        </div>
      )}
      {!projectId ? (
        <EmptyState title="Choose an evaluation workspace">
          <p>Select a workspace to view its datasets.</p>
        </EmptyState>
      ) : (
        <QueryView
          query={datasets}
          errorHint={
            reading
              ? () => <Link to={library}>Back to datasets</Link>
              : undefined
          }
          loading={<p role="status">Loading dataset revisions…</p>}
        >
          {(rows) => {
            if (reading) {
              const meta = rows.find(
                (r) => r.datasetId === dataset && r.revision === revision,
              );
              return meta ? (
                <DatasetReader
                  key={readerURL(meta)}
                  meta={meta}
                  workspace={workspace}
                  caseId={caseId}
                />
              ) : (
                <EmptyState title="Dataset revision unavailable">
                  <Link to={library}>Back to datasets</Link>
                </EmptyState>
              );
            }
            return (
              <section className="ds-inventory">
                <h2>Dataset revisions</h2>
                {rows.length === 0 && (
                  <EmptyState title="No datasets yet">
                    <p>
                      Create a dataset or import JSON to add the first revision.
                    </p>
                  </EmptyState>
                )}
                {rows.map((r) => (
                  <Link
                    key={readerURL(r)}
                    to={readerURL(r)}
                    className="ds-inventory-row"
                  >
                    <span className="ds-file-icon">
                      <Icon name="artifacts" size={20} />
                    </span>
                    <strong>{r.name}</strong>
                    <code>{r.revision}</code>
                    <span>
                      {r.caseCount} {r.caseCount === 1 ? "case" : "cases"} ·{" "}
                      {r.source
                        ? r.source.system + "/" + r.source.id
                        : "Native"}
                    </span>
                    <Icon name="chevron-right" size={16} />
                  </Link>
                ))}
              </section>
            );
          }}
        </QueryView>
      )}
    </div>
  );
}
