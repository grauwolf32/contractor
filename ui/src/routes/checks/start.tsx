import { useQuery } from "@tanstack/react-query";
import { getAudit } from "../../api/audits";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { ErrorNotice } from "../../app/error-notice";
import { Button } from "../../ui";
import { startCheckPath } from "../projects/project-sections";
import { useLaunchMaterial } from "../artifacts/launch-material";
import { canRepeat } from "./start/reuse";
import { useProfileDetail } from "./start/data";
import { Link, useSearchParams } from "react-router";

import { PublicAPIError } from "../../api/error";
import { PROJECT_ID_PATTERN } from "../../api/projects";
import { useDocumentTitle } from "../../app/document-title";
import { useProject } from "./start/data";
import { ProjectPicker } from "./start/project-picker";
import { StartCheckPage } from "./start/start-page";

import "./start/start.css";

/**
 * Start a check (/checks/new). `project` chooses the project (without it the
 * page asks for one), `objective` prefills the objective and `type` (a check
 * type name) preselects the check type (.local/docs/design/ui/v3b-build-contract.md
 * §5).
 */
export function StartCheckRoute() {
  const [params] = useSearchParams();
  const projectId = params.get("project") ?? "";
  const objective = params.get("objective") ?? "";
  useDocumentTitle("Start a check");
  if (projectId === "") return <ProjectPicker />;
  if (!PROJECT_ID_PATTERN.test(projectId))
    return (
      <ProjectPicker notice="The link names a project that does not exist. Choose a project." />
    );
  return (
    <ProjectGate
      // A new project or objective in the URL starts a new form.
      key={JSON.stringify([
        projectId,
        objective,
        params.get("repeat"),
        params.get("material"),
        params.get("namespace"),
        params.get("revision"),
      ])}
      projectId={projectId}
      objective={objective}
    />
  );
}

function ProjectGate({
  projectId,
  objective,
}: {
  projectId: string;
  objective: string;
}) {
  const project = useProject(projectId);
  if (
    project.data === undefined &&
    project.error instanceof PublicAPIError &&
    project.error.status === 404
  )
    return (
      <ProjectPicker notice="This project was not found. It may have been deleted. Choose a project." />
    );
  return <SetupGate projectId={projectId} objective={objective} />;
}

function SetupGate({
  projectId,
  objective,
}: {
  projectId: string;
  objective: string;
}) {
  const api = usePublicAPI();
  const [params] = useSearchParams();
  const id = params.get("repeat");
  const material = useLaunchMaterial(projectId, params);
  const previous = useQuery({
    queryKey: queryKeys.audits.detail(id ?? ""),
    queryFn: ({ signal }) => getAudit(api, id ?? "", signal),
    enabled: id !== null,
    retry: false,
  });
  const audit =
    previous.data?.projectId === projectId && canRepeat(previous.data)
      ? previous.data
      : undefined;
  const detail = useProfileDetail(audit ? { ref: audit.profile } : undefined);
  const fresh = <Link to={startCheckPath(projectId)}>Start from scratch</Link>;
  for (const read of [
    material,
    id === null ? undefined : previous,
    audit ? detail : undefined,
  ]) {
    if (read?.isError && read.data === undefined)
      return (
        <div>
          <ErrorNotice
            error={read.error}
            context="Could not load the saved setup."
          />
          <Button onClick={() => void read.refetch()}>Retry</Button> {fresh}
        </div>
      );
    if (read?.isPending) return <p role="status">Loading saved setup…</p>;
  }
  if (id !== null) {
    if (
      !audit ||
      !detail.data ||
      detail.data.ref.digest !== audit.profile.digest ||
      material
    )
      return (
        <p role="alert">
          This check cannot be repeated in this project. {fresh}
        </p>
      );
    if (detail.data.policy.active_operations !== "prohibited")
      return (
        <p>
          Review the current scope and permissions in a fresh setup.{" "}
          <Link to={startCheckPath(projectId, "", audit.profile.name)}>
            Set up this check type
          </Link>
        </p>
      );
    return (
      <StartCheckPage
        projectId={projectId}
        initialObjective={audit.scope.objective ?? ""}
        repeat={{ audit, profile: detail.data }}
      />
    );
  }
  return (
    <StartCheckPage
      projectId={projectId}
      initialObjective={objective}
      material={material?.data}
    />
  );
}
