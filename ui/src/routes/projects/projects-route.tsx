import { useCallback, useState } from "react";
import { Link, useLocation, useParams, useSearchParams } from "react-router";

import { useGuardedNavigate } from "../../app/page-location";
import { PaneLayout } from "../../ui";
import { useProjectActivity } from "./project-activity";
import { usePortfolioView } from "./portfolio-data";
import { ProjectPortfolio } from "./portfolio";
import { NewProjectDialog } from "./new-project-dialog";
import { useNewProjectKeys } from "./new-project-keys";
import { ProjectDraftsContext } from "./project-drafts";
import { ProjectListPane } from "./project-list-pane";
import { projectPath, projectSectionOf } from "./project-sections";
import { ProjectWorkspace } from "./project-workspace";

import "./projects.css";

/**
 * /projects and /projects/:projectId (with its sections) in one component,
 * so choosing a project keeps the list pane mounted. The selected project is
 * the path; `?new=1` on /projects opens the New project dialog.
 */
export function ProjectsRoute() {
  const { projectId } = useParams();
  const activity = useProjectActivity();
  const { pathname, state } = useLocation();
  const portfolio = usePortfolioView(projectId === undefined, activity);
  const fromList = state?.projectList != null;
  const navigate = useGuardedNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const [creating, setCreating] = useState(false);
  const createKeys = useNewProjectKeys();
  const [drafts, setDrafts] = useState<readonly string[]>([]);
  const reportDraft = useCallback((draft: string, unsaved: boolean) => {
    setDrafts((current) =>
      current.includes(draft) === unsaved
        ? current
        : unsaved
          ? [...current, draft]
          : current.filter((item) => item !== draft),
    );
  }, []);
  const requested = projectId === undefined && searchParams.get("new") === "1";
  const section =
    projectId === undefined ? "" : projectSectionOf(pathname, projectId);
  // J / K move through projects only where the section has no list of its
  // own to move through, and never away from an unsaved draft (project
  // details being edited, an objective typed into the composer).
  const keyboard =
    drafts.length === 0 &&
    (projectId === undefined || section === "" || section === "settings");

  function closeCreate() {
    setCreating(false);
    if (requested) {
      const next = new URLSearchParams(searchParams);
      next.delete("new");
      setSearchParams(next, { replace: true });
    }
  }

  return (
    <ProjectDraftsContext value={reportDraft}>
      <PaneLayout
        className={projectId === undefined ? "pf-panes" : ""}
        listLabel="Projects"
        detailLabel={projectId === undefined ? "Project portfolio" : "Project"}
        showDetail={projectId !== undefined || !searchParams.has("list")}
        backLink={
          projectId === undefined
            ? { to: "/projects?list=1", label: "Project list" }
            : {
                to: fromList ? "/projects?list=1" : "/projects",
                label: "Back to projects",
                state: fromList
                  ? { projectList: state.projectList }
                  : undefined,
              }
        }
        list={
          <>
            {projectId === undefined && (
              <Link className="pf-back" to="/projects">
                ← Portfolio
              </Link>
            )}
            <ProjectListPane
              activity={activity}
              selectedId={projectId}
              keyboard={keyboard}
              onNewProject={() => setCreating(true)}
            />
          </>
        }
        detail={
          projectId === undefined ? (
            <ProjectPortfolio
              view={portfolio}
              activity={activity}
              onNewProject={() => setCreating(true)}
            />
          ) : (
            <ProjectWorkspace key={projectId} projectId={projectId} />
          )
        }
      />
      {creating || requested ? (
        <NewProjectDialog
          kind="project"
          keys={createKeys}
          wording={{
            title: "New project",
            closeLabel: "Close new project form",
            submitLabel: "Create project",
          }}
          onClose={closeCreate}
          onCreated={(project) => {
            setCreating(false);
            // Opened from ?new=1: Back must not reopen the dialog.
            void navigate(projectPath(project.projectId), {
              replace: requested,
            });
          }}
        />
      ) : null}
    </ProjectDraftsContext>
  );
}
