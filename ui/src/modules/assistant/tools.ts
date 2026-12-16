export const assistantWorkflow = "assistant-chat@3";

// Display names and destinations live in the client. A model response never
// determines a navigation target, a method to call or a write.
export const toolGroups = {
  find_projects: [
    "Projects",
    "projects",
    "Find active projects and recent updates",
  ],
  get_checks: ["Checks", "checks", "Progress, deadlines and completed work"],
  get_runs: ["Runs", "runs", "Outcomes, timing and failure costs"],
  get_review_activity: ["Review", "checklist", "Queue and analyst decisions"],
  find_materials: [
    "Materials",
    "docs",
    "Search names, categories and revisions",
  ],
  prepare_report: ["Reports", "reports", "Draft a team update for review"],
  compare_activity: ["Analytics", "trend", "Compare activity and LLM spend"],
  get_eval_leaderboard: [
    "Evals",
    "evals",
    "Compare quality and cost by variant",
  ],
} as const;
export type Group = keyof typeof toolGroups;
export const allTools = {
  ...toolGroups,
  get_hypotheses_summary: ["Hypotheses", "checks"],
  get_facts_summary: ["Facts", "docs"],
  get_findings_summary: ["Findings", "checklist"],
} as const;
type Tool = keyof typeof allTools;
export function usesPeriod(tool: Tool) {
  return (
    tool === "get_checks" ||
    tool === "get_runs" ||
    tool === "get_review_activity" ||
    tool === "prepare_report" ||
    tool === "compare_activity"
  );
}

export interface ToolView {
  scope: "allProjects" | "project";
  asOf: string;
  note: string;
  more: boolean;
  metrics: { label: string; value: string }[];
  columns: string[];
  rows: { cells: string[] }[];
}
export interface ToolCall {
  tool: Tool;
  durationMs: number;
  days?: 7 | 30;
  view?: ToolView;
}
export interface AssistantReply {
  answer: string;
  calls: ToolCall[];
  omitted: boolean;
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && !!value && !Array.isArray(value);
}
function cell(value: unknown): value is string {
  return typeof value === "string" && Array.from(value).length <= 240;
}
function validView(v: unknown, project: boolean): v is ToolView {
  if (
    !record(v) ||
    v.scope !== (project ? "project" : "allProjects") ||
    !cell(v.asOf) ||
    !Number.isFinite(Date.parse(v.asOf)) ||
    typeof v.more !== "boolean" ||
    !cell(v.note) ||
    !Array.isArray(v.metrics) ||
    v.metrics.length > 12 ||
    !v.metrics.every(
      (m: unknown) => record(m) && cell(m.label) && cell(m.value),
    ) ||
    !Array.isArray(v.columns) ||
    v.columns.length > 6 ||
    !v.columns.every(cell)
  )
    return false;
  const n = v.columns.length;
  return (
    Array.isArray(v.rows) &&
    v.rows.length <= 6 &&
    v.rows.every(
      (row: unknown) =>
        record(row) &&
        Array.isArray(row.cells) &&
        n > 0 &&
        row.cells.length === n &&
        row.cells.every(cell),
    )
  );
}
function validCall(c: unknown, project: boolean): c is ToolCall {
  if (
    !record(c) ||
    typeof c.tool !== "string" ||
    !Object.hasOwn(allTools, c.tool) ||
    typeof c.durationMs !== "number" ||
    !Number.isSafeInteger(c.durationMs) ||
    c.durationMs < 0 ||
    (c.days !== undefined && c.days !== 7 && c.days !== 30)
  )
    return false;
  const timed = usesPeriod(c.tool as Tool);
  if (!timed && c.days !== undefined) return false;
  if (timed && c.view !== undefined && c.days === undefined) return false;
  if (c.view === undefined) return true;
  if (project ? c.tool === "get_eval_leaderboard" : c.tool === "find_materials")
    return false;
  return validView(c.view, project);
}

export function parseReply(
  text: string,
  projectId: string,
): AssistantReply | undefined {
  try {
    const data: unknown = JSON.parse(text);
    if (
      !record(data) ||
      typeof data.answer !== "string" ||
      !data.answer.trim() ||
      typeof data.omitted !== "boolean" ||
      !Array.isArray(data.calls) ||
      data.calls.length > 16 ||
      !data.calls.every((c: unknown) => validCall(c, !!projectId))
    )
      return;
    return { answer: data.answer, calls: data.calls, omitted: data.omitted };
  } catch {
    return;
  }
}

export function sources(id: string, days: 7 | 30 = 7) {
  const period =
    "&days=" + days + (id ? "&projectId=" + encodeURIComponent(id) : "");
  return {
    spend: "/runs?view=spend" + period,
    checks: "/checks?view=efficiency" + period,
    review: "/issues?view=review" + period,
    failures: "/runs?view=failures" + period,
    reports:
      "/reports?days=" +
      days +
      (id ? "&project=" + encodeURIComponent(id) : ""),
  };
}

export function toolSource({ tool, days }: ToolCall, id: string) {
  const project = id ? "/projects/" + encodeURIComponent(id) : "";
  const paths = sources(id, days);
  switch (tool) {
    case "find_projects":
      return project || "/projects";
    case "get_checks":
      return paths.checks;
    case "get_runs":
      return paths.failures;
    case "get_review_activity":
      return paths.review;
    case "find_materials":
      return project + "/artifacts";
    case "prepare_report":
      return paths.reports;
    case "compare_activity":
      return paths.spend + (id ? "&group=workflow" : "");
    case "get_eval_leaderboard":
      return "/evals/leaderboard";
    case "get_facts_summary":
      return project ? project + "/facts" : "/issues";
    case "get_findings_summary":
      return project ? project + "/findings" : "/issues";
    case "get_hypotheses_summary":
      return project ? project + "/audits" : "/checks";
  }
}
