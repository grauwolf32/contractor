import { Icon } from "../app/icon";
import type { Spend } from "../api/run-spend";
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
      {scope && (
        <label className="picker">
          <select
            aria-label="Scope"
            value={scope}
            onChange={(e) => filter("scope", e.target.value)}
          >
            <option value="project">Projects</option>
            <option value="eval">Evals</option>
          </select>
          <Icon name="chevron-down" size={14} />
        </label>
      )}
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
