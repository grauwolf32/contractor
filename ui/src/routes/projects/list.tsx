import { Icon } from "../../app/icon";
import { listEvalExperiments } from "../../api/evals";
import { experimentPath, evalStateLabel } from "../evals/labels";
import { rates } from "../evals/experiment-filters";
import { rate } from "../evals/efficiency-data";
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { usePublicAPI } from "../../api/context";
import { listProjects, type Project } from "../../api/projects";
import { queryKeys } from "../../api/query-keys";
import { compactId } from "../../app/format";
import { CursorControls } from "../../app/cursor-controls";
import { useDocumentTitle } from "../../app/document-title";
import { useGuardedNavigate } from "../../app/page-location";
import { useCursorStack } from "../../app/pagination";
import { QueryView } from "../../app/query-view";
import { RecordedTime } from "../../app/recorded-time";
import { RefreshButton } from "../../app/refresh-button";
import { Button } from "../../ui";
import { useEvalProjects } from "../evals/queries";
import { useProjectSearch } from "./project-search";
import { EvaluationActivity } from "./evaluation-activity";
import { EvaluationWorkspaceDialog } from "../evals/workspace-dialog";
import { ProjectsRoute } from "./projects-route";
import { pollWhileAnyDeleting } from "./use-project-deletion";

import "./collection.css";

/**
 * /projects. The same component serves /projects/:projectId, so choosing a
 * project keeps the list pane mounted (see ProjectsRoute).
 */
export const ProjectListRoute = ProjectsRoute;

/**
 * Evaluation workspaces at /evals/workspaces: Projects of kind
 * `evaluation` that hold experiments and datasets. They keep their own
 * layout and wording (S06: "Eval workspaces retain their existing layout").
 */
export function EvaluationListRoute() {
  useDocumentTitle("Evaluation workspaces");
  const api = usePublicAPI();
  const navigate = useGuardedNavigate();
  const pages = useCursorStack();
  const [active, setActive] = useState("");
  const [createOpen, setCreateOpen] = useState(false);
  const cursor = pages.cursor;
  const search = useProjectSearch(
    "Search workspaces",
    "Workspace search pages",
  );
  const inventory = useEvalProjects(search.searching);
  const page = useQuery({
    enabled: !search.searching,
    queryKey: queryKeys.projects.list("evaluation", cursor),
    queryFn: ({ signal }) =>
      listProjects(
        api,
        {
          kind: "evaluation",
          ...(cursor === undefined ? {} : { cursor }),
        },
        signal,
      ),
    refetchInterval: pollWhileAnyDeleting,
  });

  const data = search.searching ? inventory.data : page.data?.items;
  const { error, isFetching, refetch } = search.searching ? inventory : page;
  const { visible, count, pagination } = search.results(data ?? []);
  return (
    <section className="route-page projects-page evals-page">
      <header className="route-header-row">
        <div>
          <h2>Evaluation workspaces</h2>
          <p className="lede">
            Manage the workspaces that hold experiments, datasets and recorded
            execution history.
          </p>
        </div>
        <Button variant="primary" onClick={() => setCreateOpen(true)}>
          New workspace
        </Button>
      </header>

      {createOpen ? (
        <EvaluationWorkspaceDialog
          onClose={() => setCreateOpen(false)}
          onCreated={(project) => {
            setCreateOpen(false);
            void navigate(
              `/evals/workspaces/${encodeURIComponent(project.projectId)}`,
            );
          }}
        />
      ) : null}

      <div className="project-list-heading">
        {search.field}
        <span role="status" className="ui-caption">
          {data !== undefined &&
            (search.searching
              ? `${count} of ${data.length}`
              : `${count} shown`)}
        </span>
        <RefreshButton
          isFetching={isFetching}
          onRefresh={() => void refetch()}
          size="sm"
        />
      </div>

      <QueryView
        query={{
          data: data === undefined ? undefined : visible,
          error,
          isFetching,
          refetch,
        }}
        loading={
          <p className="loading-copy" role="status">
            Loading workspaces…
          </p>
        }
        errorContext="Could not load evaluation workspaces"
        onRetry={() => void refetch()}
        isEmpty={(items) => items.length === 0}
        empty={
          search.searching ? (
            <p className="ui-caption">
              No matching workspaces. Try a different name, description or ID.
            </p>
          ) : (
            <div className="empty-state ui-panel">
              <p className="eyebrow">Nothing here yet</p>
              <h3>Create your first evaluation workspace</h3>
              <p>
                A workspace holds datasets and experiments. Create an experiment
                inside it to compare two variants.
              </p>
              <Button variant="primary" onClick={() => setCreateOpen(true)}>
                New workspace
              </Button>
            </div>
          )
        }
      >
        {(items) => {
          const selected =
            items.find((item) => item.projectId === active) ?? items[0];
          return (
            <div className="workspace-shelf">
              <div className="workspace-names">
                {items.map((item) => (
                  <button
                    type="button"
                    aria-pressed={selected === item}
                    onClick={() => setActive(item.projectId)}
                    key={item.projectId}
                  >
                    <Icon name="projects" size={16} />
                    <span>
                      {item.name}
                      {item.lifecycle === "deleting" && (
                        <small>Deletion in progress</small>
                      )}
                    </span>
                    <Icon name="chevron-right" size={14} />
                  </button>
                ))}
              </div>
              {selected && (
                <WorkspacePreview key={selected.projectId} project={selected} />
              )}
            </div>
          );
        }}
      </QueryView>

      {search.searching ? (
        pagination
      ) : (
        <CursorControls
          label="Workspace pages"
          {...pages.controls(page.data?.page)}
        />
      )}
    </section>
  );
}

function WorkspacePreview({ project }: { project: Project }) {
  const { projectId, lifecycle, name } = project;
  const api = usePublicAPI();
  const query = { projectId, limit: 5 };
  const experiments = useQuery({
    enabled: lifecycle === "active",
    queryKey: queryKeys.evals.list(query),
    queryFn: ({ signal }) => listEvalExperiments(api, query, signal),
    retry: false,
    staleTime: 30000,
  });
  const path = "/evals/workspaces/" + encodeURIComponent(projectId);
  return (
    <article className="workspace-current">
      <div className="workspace-summary">
        <div>
          <h3>
            <Link to={path}>{name}</Link>
          </h3>
          {project.description && <p>{project.description}</p>}
          <small>
            Updated <RecordedTime value={project.updatedAt} /> ·{" "}
            <code title={projectId}>{compactId(projectId)}</code>
          </small>
        </div>
        <Link to={path}>
          {lifecycle === "deleting"
            ? "View deletion status →"
            : "Open workspace →"}
        </Link>
      </div>
      {lifecycle === "active" && (
        <>
          <div className="workspace-links">
            <Link
              to={
                "/evals/datasets?" + new URLSearchParams({ project: projectId })
              }
            >
              <Icon name="dataset" size={14} /> Datasets
            </Link>
            <Link
              to={"/evals/new?" + new URLSearchParams({ project: projectId })}
            >
              <Icon name="plus" size={14} /> New experiment here
            </Link>
          </div>
          <EvaluationActivity projectId={projectId} />
          <header className="workspace-summary">
            <h4>Recent experiments</h4>
            <Link to={"/evals?" + new URLSearchParams({ projectId })}>
              Open list →
            </Link>
          </header>
          <QueryView
            query={experiments}
            errorContext="Could not load experiments"
            isEmpty={(page) => page.items.length === 0}
            empty={<p>No experiments here yet.</p>}
          >
            {(page) =>
              page.items.map((item) => {
                const stats = rates(item);
                return (
                  <Link
                    key={item.experimentId}
                    className="workspace-experiment"
                    to={experimentPath(
                      item.experimentId,
                      item.state === "draft" ? "setup" : "efficiency",
                    )}
                  >
                    <Icon name="evals" size={15} />
                    <span>
                      {item.name}
                      <small>{item.datasetId}</small>
                    </span>
                    <b>
                      {stats
                        ? rate(stats.pass) + "% pass · B"
                        : evalStateLabel(item.state).label}
                    </b>
                    <Icon name="chevron-right" size={13} />
                  </Link>
                );
              })
            }
          </QueryView>
        </>
      )}
    </article>
  );
}
