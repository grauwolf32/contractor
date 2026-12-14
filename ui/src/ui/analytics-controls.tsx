import { Icon } from "../app/icon";
import type { Spend } from "../api/run-spend";
import { Button } from "./button";

export function AnalyticsControls({
  scope,
  projectId,
  days,
  filter,
  data,
}: {
  scope?: string;
  projectId: string;
  days: number;
  filter: (key: string, value: string) => void;
  data: Pick<Spend, "projects"> | undefined;
}) {
  const missing =
    projectId && !data?.projects.some((p) => p.projectId === projectId);
  return (
    <div className="controls">
      {scope && <RunScopePicker scope={scope} filter={filter} />}
      <label className="picker">
        <Icon name="projects" size={15} />
        <select
          aria-label="Project"
          value={projectId}
          onChange={(e) => filter("projectId", e.target.value)}
        >
          <option value="">All projects</option>
          {missing && (
            <option value={projectId}>
              {data ? "No activity for project" : "Selected project"}
            </option>
          )}
          {data?.projects.map((p) => (
            <option key={p.projectId} value={p.projectId}>
              {p.name}
            </option>
          ))}
        </select>
        <Icon name="chevron-down" size={14} />
      </label>
      <label className="picker">
        <Icon name="calendar" size={15} />
        <select
          aria-label="Period"
          value={days}
          onChange={(e) => filter("days", e.target.value)}
        >
          <option value="7">Last 7 days</option>
          <option value="30">Last 30 days</option>
        </select>
        <Icon name="chevron-down" size={14} />
      </label>
    </div>
  );
}

export function RunScopePicker({
  scope,
  filter,
}: {
  scope: string;
  filter: (key: string, value: string) => void;
}) {
  return (
    <div role="group" aria-label="Run scope" className="runs-scope-picker">
      {(
        [
          ["all", "All"],
          ["project", "Projects"],
          ["eval", "Evals"],
        ] as const
      ).map(([id, label]) => (
        <Button
          variant="ghost"
          size="xs"
          key={id}
          aria-pressed={scope === id}
          onClick={() => {
            if (scope !== id) filter("scope", id);
          }}
        >
          {label}
        </Button>
      ))}
    </div>
  );
}
