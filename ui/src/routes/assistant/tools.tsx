import { useState } from "react";
import { Link } from "react-router";
import { Icon } from "../../app/icon";
import {
  allTools,
  toolGroups,
  toolSource,
  isDirectory,
  usesPeriod,
  type Group,
  type ToolCall,
  type ToolView,
} from "../../modules/assistant/tools";
import type { Turn } from "../../modules/assistant/conversation";
import { Modal } from "./pickers";
import type { ChatModel } from "./use-conversation";

const questions: Record<Group, string> = {
  compare_review_projects:
    "Compare the current counts of hypotheses, findings, facts and marked duplicates for each project in this chat scope. Include coverage.",
  list_review_hypotheses:
    "List current hypotheses with their statements, projects, checks and revisions. Show what you read, including any gaps.",
  list_review_findings:
    "List individual findings by project with titles, review status and severity. Give the coverage.",
  list_review_facts:
    "List individual facts by project with titles and review status. Give the coverage.",
  suggest_duplicates:
    "Read all pages of findings in this scope and decide which are likely duplicates. Propose groups with an original and a reason. Separate cross-project similarities and state coverage.",
  find_projects: "Show active projects and when they last changed.",
  get_checks: "Summarize recent check progress, deadlines and costs.",
  get_runs: "Compare run outcomes, timings and failure costs.",
  get_review_activity:
    "Summarize the review queue and compare analyst decisions with the previous period.",
  find_materials: "List current project materials, categories and revisions.",
  prepare_report:
    "Draft a team report with completed checks, review backlog and spend. Include coverage gaps.",
  compare_activity:
    "Compare activity and LLM spend with the previous period. Show the largest contributors and any coverage gaps.",
  get_eval_leaderboard:
    "Compare pass counts and costs for the latest compatible leaderboard series. Flag incomplete comparisons.",
};

export function ToolPicker({
  model,
  close,
}: {
  model: ChatModel;
  close: () => void;
}) {
  const [days, setDays] = useState(7);
  const project = !!model.chat.projectId;
  return (
    <Modal title="Assistant tools" close={close}>
      <div className="as-tool-heading">
        <span>{model.name}</span>
        <div role="group" aria-label="Reporting period">
          {[7, 30].map((n) => (
            <button
              key={n}
              aria-pressed={days === n}
              onClick={() => setDays(n)}
            >
              {n} days
            </button>
          ))}
        </div>
      </div>
      <p>
        Choose a question to send. Reports stay in chat until you save them.
      </p>
      <div className="as-tool-choices">
        {(Object.keys(toolGroups) as Group[]).map((key) => {
          const [label, icon, detail] = toolGroups[key];
          const reason =
            !project && key === "find_materials"
              ? "Choose a project to search materials"
              : project && key === "get_eval_leaderboard"
                ? "Available in All projects"
                : "";
          return (
            <button
              key={key}
              className="as-choice"
              disabled={!!reason || model.busy}
              onClick={() => {
                close();
                void model.send(
                  questions[key] +
                    (usesPeriod(key)
                      ? " Use the last " + days + " UTC days."
                      : ""),
                  "tools",
                );
              }}
            >
              <Icon name={icon} size={19} />
              <span>
                {label}
                <small>{reason || detail}</small>
              </span>
              {!reason && <Icon name="arrow-right" size={14} />}
            </button>
          );
        })}
      </div>
    </Modal>
  );
}

function ReviewRows({
  view,
  tool,
}: {
  view: ToolView;
  tool: ToolCall["tool"];
}) {
  const [shown, setShown] = useState(8);
  const proposals = tool === "suggest_duplicates";
  const start =
    (Number(view.metrics.find((m) => m.label === "Page")?.value || 1) - 1) *
    128;
  return (
    <div className="as-directory">
      {view.rows.slice(0, shown).map(({ cells }, i) => {
        const [key, pid, project, title, check, detail] = cells as [
          string,
          string,
          string,
          string,
          string,
          string,
        ];
        if (tool === "compare_review_projects")
          return (
            <Link key={i} to={"/projects/" + encodeURIComponent(key)}>
              <strong>{pid}</strong>
              <small>
                {project} hypotheses · {title} findings · {check} facts ·{" "}
                {detail} marked duplicates
              </small>
            </Link>
          );
        if (proposals)
          return (
            <div key={i} className="as-proposal">
              {detail && (
                <div className="as-reason">
                  <b>Group {key}</b> {detail}
                </div>
              )}
              <Link
                to={
                  "/issues/" +
                  encodeURIComponent(title) +
                  "/" +
                  encodeURIComponent(check)
                }
              >
                <small>
                  {detail ? "Proposed original" : "Possible duplicate"} · {pid}
                </small>
                <strong>{project}</strong>
              </Link>
            </div>
          );
        const hypothesis = tool === "list_review_hypotheses";
        return (
          <Link
            key={i}
            to={
              hypothesis
                ? "/checks?check=" + encodeURIComponent(check)
                : "/issues/" +
                  encodeURIComponent(pid) +
                  "/" +
                  encodeURIComponent(key)
            }
          >
            <small>
              #{start + i + 1} · {project} ·{" "}
              {hypothesis ? "Revision " + detail : check + " · " + detail}
            </small>
            <strong>{title}</strong>
          </Link>
        );
      })}
      {view.rows.length > shown && (
        <button
          type="button"
          className="as-show-rows"
          onClick={() => setShown((n) => n + 16)}
        >
          Show more · {view.rows.length - shown} remaining
        </button>
      )}
    </div>
  );
}
function ResultBody({
  view,
  title,
  tool,
}: {
  view: ToolView;
  title: string;
  tool: ToolCall["tool"];
}) {
  const { metrics, columns, rows } = view;
  return (
    <>
      {metrics.length > 0 && (
        <dl className="as-figures">
          {metrics
            .filter((m) => m.label !== "Snapshot")
            .map((m, i) => (
              <div key={i}>
                <dt>{m.label}</dt>
                <dd>{m.value}</dd>
              </div>
            ))}
        </dl>
      )}
      {isDirectory(tool) && rows.length > 0 && (
        <ReviewRows view={view} tool={tool} />
      )}
      {!isDirectory(tool) && rows.length > 0 && (
        <div
          className="as-grid-wrap"
          data-wide={columns.length >= 3 || undefined}
          tabIndex={0}
          role="region"
          aria-label={title + " data"}
        >
          <table>
            <thead>
              <tr>
                {columns.map((k, i) => (
                  <th key={i} scope="col">
                    {k}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i}>
                  {r.cells.map((c, j) =>
                    j === 0 ? (
                      <th key={j} scope="row">
                        {c}
                      </th>
                    ) : (
                      <td key={j} data-label={columns[j]}>
                        {c}
                      </td>
                    ),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {rows.length === 0 && columns.length > 0 && !view.more && (
        <p>
          {tool === "suggest_duplicates"
            ? "No groups proposed."
            : "No matching rows."}
        </p>
      )}
      {view.more && (
        <p className="as-partial">
          {isDirectory(tool)
            ? "Partial view · This card does not cover every record."
            : "Partial list · Open the source for more."}
        </p>
      )}
      <p>{view.note}</p>
    </>
  );
}

function ResultCard({
  call,
  projectId,
  expanded,
}: {
  call: ToolCall;
  projectId: string;
  expanded: boolean;
}) {
  const [title, icon] = allTools[call.tool],
    { view } = call;
  const top =
    view?.metrics.find((m) => m.label === "Records") ?? view?.metrics[0];
  return (
    <details className="as-call" open={expanded}>
      <summary>
        <span className="as-call-icon">
          <Icon name={icon} size={16} />
        </span>
        <b>{title}</b>
        <span className="as-preview">
          {view
            ? top
              ? top.label + " · " + top.value
              : view.rows.length + " rows"
            : ""}
        </span>
        <span className={view ? "as-ok" : "as-partial"}>
          <Icon name={view ? "check" : "warning"} size={14} />
          {view ? "Done" : "Unavailable"}
        </span>
        <Icon name="chevron-down" size={15} />
      </summary>
      <div className="as-call-data">
        {view ? (
          <ResultBody view={view} title={title} tool={call.tool} />
        ) : (
          <p>
            The tool returned no usable data for this request. Values are
            unknown.
          </p>
        )}
        <div className="as-call-source">
          <span>
            {call.durationMs} ms
            {view && (
              <>
                {" "}
                ·{" "}
                <time dateTime={view.asOf}>
                  {new Date(view.asOf)
                    .toISOString()
                    .slice(0, 16)
                    .replace("T", " ")}{" "}
                  UTC
                </time>
              </>
            )}
          </span>
          {view && (
            <Link to={toolSource(call, projectId)}>
              Open source <Icon name="open" size={12} />
            </Link>
          )}
        </div>
      </div>
    </details>
  );
}

export function ToolResults({
  turn,
  projectId,
}: {
  turn: Turn;
  projectId: string;
}) {
  const calls = turn.calls ?? [];
  if (!calls.length && !turn.omitted) return null;
  return (
    <section className="as-tool-results" aria-label="Tool activity">
      <div className="as-tool-title">
        <Icon name="tool" size={14} />
        Tool activity{" "}
        <b>
          {calls.length}
          {turn.omitted && "+"}
        </b>
      </div>
      {calls.map((call, i) => (
        <ResultCard
          key={i}
          call={call}
          projectId={projectId}
          expanded={
            calls.some((c) => c.tool === "suggest_duplicates" && c.view)
              ? call.tool === "suggest_duplicates"
              : i === 0
          }
        />
      ))}
      {turn.omitted && (
        <p className="as-partial">
          Some call details were omitted to fit the reply limit.
        </p>
      )}
    </section>
  );
}
