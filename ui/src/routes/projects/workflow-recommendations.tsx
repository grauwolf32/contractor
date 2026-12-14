import { Link, useLocation, useSearchParams } from "react-router";
import { useLaunchMaterial } from "../artifacts/launch-material";
import { projectPath } from "./project-sections";
import type { ArtifactMetadata } from "../../api/artifacts";
import { WorkflowRunDrawer } from "../workflows/run-drawer";
import { useQuery } from "@tanstack/react-query";
import { useId, useMemo, useState } from "react";

import { usePublicAPI } from "../../api/context";
import { useProjectArtifactInventory } from "./inventory";
import { queryKeys } from "../../api/query-keys";
import { getWorkflow } from "../../api/workflows";
import { WorkflowCard } from "../workflows/card";
import { useWorkflowFamilies } from "../workflows/families";
import { useWorkflowInventory } from "../workflows/inventory";
import { artifactOptionKey } from "../../run-drafts/validation";
import { ErrorNotice } from "../../app/error-notice";
import { WorkflowRunForm } from "../workflows/run-form";
import {
  workflowDescription,
  workflowDisplayName,
  workflowSelector,
} from "../workflows/presentation";
import {
  buildWorkflowCompatibility,
  type WorkflowCompatibility,
} from "./recommendations";
import { ProjectSectionActions } from "./navigation";
import { plural } from "../../app/format";
import { QueryView } from "../../app/query-view";
import { Button, FilterChips } from "../../ui";

import "./projects.css";

type WorkflowFilter = "recommended" | "all" | "missing";

/** Matching is by media type only, so the views say "format matches". */
const WORKFLOW_FILTERS: readonly { value: WorkflowFilter; label: string }[] = [
  { value: "recommended", label: "Format matches" },
  { value: "all", label: "All workflows" },
  { value: "missing", label: "Missing inputs" },
];

function selector(item: WorkflowCompatibility): string {
  return workflowSelector(item.workflow);
}

function ProjectWorkflowLauncher({
  projectId,
  selection,
  material,
  onClose,
}: {
  projectId: string;
  selection: WorkflowCompatibility;
  material: ArtifactMetadata | undefined;
  onClose: () => void;
}) {
  const api = usePublicAPI();
  const workflow = useQuery({
    queryKey: queryKeys.workflows.detail(
      selection.workflow.ref.name,
      selection.workflow.ref.version,
    ),
    queryFn: () =>
      getWorkflow(
        api,
        selection.workflow.ref.name,
        selection.workflow.ref.version,
      ),
  });
  const initialArtifacts = useMemo(() => {
    const selected = new Set(Object.values(selection.preselected));
    return Array.from(
      new Map(
        Object.values(selection.candidates)
          .flat()
          .filter((metadata) =>
            selected.has(artifactOptionKey(metadata.artifact)),
          )
          .map((metadata) => [artifactOptionKey(metadata.artifact), metadata]),
      ).values(),
    );
  }, [selection]);
  const [role, setRole] = useState<string>();
  const roles = Object.entries(selection.candidates).filter(
    ([, items]) => material && items.includes(material),
  );
  const needsRole =
    material &&
    !Object.values(selection.preselected).includes(
      artifactOptionKey(material.artifact),
    );
  function renderForm(onSubmittingChange?: (pending: boolean) => void) {
    if (needsRole && !role)
      return (
        <section className="run-draft-section">
          <h3>Where should this material go?</h3>
          <p className="ui-caption">{artifactOptionKey(material.artifact)}</p>
          <div className="ui-toolbar">
            {roles.map(([name]) => (
              <Button key={name} onClick={() => setRole(name)}>
                Use as {name.replaceAll("_", " ")}
              </Button>
            ))}
          </div>
        </section>
      );
    return (
      <QueryView
        query={workflow}
        loading={
          <p className="loading-copy" role="status">
            Loading Workflow contract…
          </p>
        }
        onRetry={() => void workflow.refetch()}
      >
        {(data) => (
          <WorkflowRunForm
            key={`${projectId}:${selector(selection)}`}
            workflow={data}
            projectId={projectId}
            initialArtifactSelections={
              role && material
                ? {
                    ...selection.preselected,
                    [role]: artifactOptionKey(material.artifact),
                  }
                : selection.preselected
            }
            initialArtifacts={
              role && material
                ? [...initialArtifacts, material]
                : initialArtifacts
            }
            {...(material ? { launchMaterial: material } : {})}
            presentation="drawer"
            {...(onSubmittingChange ? { onSubmittingChange } : {})}
          />
        )}
      </QueryView>
    );
  }
  return (
    <WorkflowRunDrawer
      workflow={selection.workflow}
      projectId={projectId}
      onClose={onClose}
    >
      {renderForm}
    </WorkflowRunDrawer>
  );
}

export function ProjectWorkflowRecommendations({
  projectId,
}: {
  projectId: string;
}) {
  const heading = useId();
  const [selection, setSelection] = useState<WorkflowCompatibility | null>(
    null,
  );
  const workflows = useWorkflowInventory();
  const artifacts = useProjectArtifactInventory(projectId);
  const [filters, setFilters] = useSearchParams();
  const source = useLaunchMaterial(projectId, filters);
  const material = source?.data;
  const artifactItems = artifacts.data;
  const compatibility = useMemo(
    () =>
      buildWorkflowCompatibility(
        workflows.data ?? [],
        artifactItems ?? [],
        material,
      ),
    [artifactItems, workflows.data, material],
  );
  const { families, selectVersion } = useWorkflowFamilies(workflows.data ?? []);

  const location = useLocation();
  const filter: WorkflowFilter =
    WORKFLOW_FILTERS.find(
      (option) => option.value === filters.get("workflowFilter"),
    )?.value ?? "recommended";
  const search = filters.get("workflowQ") ?? "";
  function updateFilter(key: string, value: string) {
    setFilters(
      (current) => {
        const next = new URLSearchParams(current);
        if (value === "") next.delete(key);
        else next.set(key, value);
        return next;
      },
      { replace: true, preventScrollReset: true, state: location.state },
    );
  }
  const setFilter = (value: WorkflowFilter) =>
    updateFilter("workflowFilter", value);
  const setSearch = (value: string) => updateFilter("workflowQ", value);
  const selectedItems = families.map((family) => {
    const selected =
      family.versions.find(
        (workflow) =>
          workflow.ref.version ===
          filters.get(`workflowVersion.${family.name}`),
      ) ?? family.workflow;
    return {
      ...family,
      workflow: selected,
      matching: compatibility.find(
        (item) => selector(item) === workflowSelector(selected),
      )!,
    };
  });
  const recommended = selectedItems.filter(
    ({ matching }) => matching.compatible && !matching.suppressed,
  );
  const visible = selectedItems.filter(
    ({ versions, matching }) =>
      (material === undefined ||
        Object.values(matching.candidates).some((items) =>
          items.includes(material),
        )) &&
      (filter === "all" ||
        (filter === "recommended"
          ? matching.compatible &&
            (material !== undefined || !matching.suppressed)
          : !matching.compatible)) &&
      versions.some((w) =>
        `${workflowDisplayName(w)} ${w.ref.name} ${workflowDescription(w)}`
          .toLowerCase()
          .includes(search.toLowerCase()),
      ),
  );

  if (source?.isError)
    return (
      <section>
        <ErrorNotice
          error={source.error}
          context="This revision could not be opened."
        />
        <Button onClick={() => void source.refetch()}>Retry</Button>{" "}
        <Link to={projectPath(projectId, "workflows")}>
          Browse all workflows
        </Link>
      </section>
    );
  if (source?.isPending || workflows.isPending || artifacts.isPending) {
    return (
      <section
        className="projects-workflows"
        id="project-workflows"
        aria-label="Workflows"
      >
        <p className="loading-copy" role="status">
          Matching Workflows to project materials…
        </p>
      </section>
    );
  }
  if (workflows.error !== null || artifacts.error !== null) {
    return (
      <section
        className="projects-workflows"
        id="project-workflows"
        aria-labelledby={heading}
      >
        <div className="projects-section-heading">
          <h3 id={heading}>Workflows whose formats match</h3>
        </div>
        <ErrorNotice error={workflows.error ?? artifacts.error} />
        <div className="ui-toolbar">
          <Button
            size="sm"
            disabled={workflows.isFetching || artifacts.isFetching}
            onClick={() => {
              void workflows.refetch();
              void artifacts.refetch();
            }}
          >
            Retry matching
          </Button>
        </div>
      </section>
    );
  }

  return (
    <section
      className="projects-workflows"
      id="project-workflows"
      aria-label="Workflows"
    >
      <div className="project-section-heading">
        <h2>Workflows</h2>
        <ProjectSectionActions>
          <span className="ui-caption">
            {plural(families.length, "workflow")} ·{" "}
            {plural(workflows.data?.length ?? 0, "version")}
          </span>
        </ProjectSectionActions>
      </div>
      {material && (
        <p className="ui-caption">
          Using <code>{artifactOptionKey(material.artifact)}</code> ·{" "}
          <Link to={projectPath(projectId, "workflows")}>Clear material</Link>
        </p>
      )}
      <div className="projects-toolbar">
        <FilterChips
          label="Workflow filters"
          options={WORKFLOW_FILTERS}
          value={filter}
          onChange={setFilter}
        />
        <label className="projects-inline-field projects-search">
          <span>Find workflow</span>
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Name or description"
          />
        </label>
      </div>
      {visible.length === 0 ? (
        <div className="projects-empty">
          <p className="projects-empty-title">
            {filter === "recommended" && recommended.length === 0
              ? "No new format matches."
              : "No matching Workflows."}
          </p>
          <p>
            Inspect all Workflows to review missing inputs or explicitly run
            again.
          </p>
          <Button
            size="sm"
            onClick={() => {
              setFilters(
                (current) => {
                  const next = new URLSearchParams(current);
                  next.set("workflowFilter", "all");
                  next.delete("workflowQ");
                  return next;
                },
                {
                  replace: true,
                  preventScrollReset: true,
                  state: location.state,
                },
              );
            }}
          >
            Show all workflows
          </Button>
        </div>
      ) : (
        <div className="workflow-family-grid">
          {visible.map(({ name, versions, workflow, matching }) => (
            <WorkflowCard
              key={name}
              workflow={workflow}
              versions={versions}
              onVersion={(version) => {
                selectVersion(name, version);
                updateFilter(`workflowVersion.${name}`, version);
              }}
              matching={matching}
              onConfigure={() => setSelection(matching)}
            />
          ))}
        </div>
      )}
      <p className="ui-caption">
        Input matches compare media types. Review content and parameters in the
        Run form.
      </p>

      {selection === null ? null : (
        <ProjectWorkflowLauncher
          projectId={projectId}
          selection={selection}
          material={material}
          onClose={() => setSelection(null)}
        />
      )}
    </section>
  );
}
