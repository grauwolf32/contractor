import { parameterSummary } from "../../run-drafts/parameters";
import { inputLabel } from "../checks/start/check-types";
import { libraryReadableName } from "../catalog/presentation";
import { type ReactNode } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { agentPath } from "../../api/agents";
import type { WorkflowResource } from "../../api/workflows";
import { formatTimeLimit, plural } from "../../app/format";
import { Icon } from "../../app/icon";
import { RefreshButton } from "../../app/refresh-button";
import { Button, TechnicalDetails } from "../../ui";
import { formatLabel } from "../artifacts/kinds";
import { LibraryDetailHeading, LibraryTag } from "../catalog/browser";
import { ServerOperationLink } from "../catalog/operation-link";
import { locationDestination } from "../catalog/navigation";
import { groupWorkflowVersions, hasNumericVersions } from "./families";
import { useWorkflowInventory } from "./inventory";
import {
  projectMaterialLabel,
  workflowDisplayName,
  workflowDescription,
  workflowSelector,
} from "./presentation";
import { WorkflowRunDrawer } from "./run-drawer";
import { WorkflowRunForm } from "./run-form";
import { WorkflowVersionSelect, WorkflowVersionTag } from "./version-select";
import "./cards.css";
import "./overview.css";

type Stage = WorkflowResource["stages"][string];

function asksOwner(stage: Stage) {
  return stage.actionGate?.askHuman || stage.operation?.ref === "human-input@1";
}

function DecisionTemplate({ stage }: { stage: Stage }) {
  const operation = stage.operation;
  if (!operation) return null;
  function literal(name: string) {
    const value = operation?.arguments[name];
    return value?.source === "literal" && typeof value.value === "string"
      ? value.value
      : undefined;
  }
  if (operation.ref === "openapi-diff@1" && literal("format_from"))
    return (
      <p>
        Formats selected at <code>{literal("format_from")}</code>
      </p>
    );
  if (operation.ref !== "human-input@1") return null;
  const options = literal("options")?.split(",");
  const timeout = Number(literal("timeout_seconds"));
  return (
    <div className="library-question">
      <strong>Question template</strong>
      <p>{literal("question")}</p>
      <div>
        {options?.map((choice) => (
          <LibraryTag key={choice}>{choice}</LibraryTag>
        ))}
        {timeout > 0 && <span>Reply within {formatTimeLimit(timeout)}</span>}
      </div>
    </div>
  );
}

function OverviewSlots({
  title,
  slots,
  output = false,
}: {
  title: string;
  slots: WorkflowResource["outputs"];
  output?: boolean;
}) {
  return (
    <section
      className="library-contract-panel"
      aria-label={title}
      data-output={output}
    >
      <header>
        <h3>
          <Icon name={output ? "download" : "projects"} />
          {title}
        </h3>
        <span>
          {plural(Object.keys(slots).length, output ? "output" : "file")}
        </span>
      </header>
      {Object.entries(slots)
        .sort(
          ([a, x], [b, y]) =>
            Number(!!y.primary) - Number(!!x.primary) ||
            Number(y.required) - Number(x.required) ||
            a.localeCompare(b),
        )
        .map(([name, slot]) => (
          <div className="library-contract-row" key={name}>
            <Icon name={name === "source" ? "projects" : "docs"} />
            <div>
              <strong>{libraryReadableName(inputLabel(name))}</strong>
              <small>{slot.mediaTypes.map(formatLabel).join(" · ")}</small>
              <LibraryTag tone={slot.primary ? "green" : undefined}>
                {slot.primary
                  ? "Primary result"
                  : slot.required
                    ? "Required"
                    : "Optional"}
              </LibraryTag>
              {output ? <small>{projectMaterialLabel(slot)}</small> : null}
            </div>
          </div>
        ))}
      {Object.keys(slots).length === 0 ? (
        <p className="library-empty-contract">None declared.</p>
      ) : null}
    </section>
  );
}

export function WorkflowOverview({
  workflow,
  refreshing,
  refresh,
  children,
}: {
  workflow: WorkflowResource;
  refreshing: boolean;
  refresh: () => void;
  children: ReactNode;
}) {
  const inventory = useWorkflowInventory(false);
  const location = useLocation();
  const navigate = useNavigate();
  const family = groupWorkflowVersions([
    ...(inventory.data ?? []),
    workflow,
  ]).find((f) => f.name === workflow.ref.name)!;
  const known =
    inventory.isSuccess &&
    inventory.data.some(
      (w) =>
        w.ref.name === workflow.ref.name &&
        w.ref.version === workflow.ref.version,
    );
  const numeric = known && hasNumericVersions(family.versions);
  const latest = family.versions[0]?.ref.version === workflow.ref.version;
  const selector = workflowSelector(workflow);
  const exactPath = `/catalog/workflows/${encodeURIComponent(workflow.ref.name)}/${encodeURIComponent(workflow.ref.version)}`;
  const stages = Object.entries(workflow.stages).sort(
    ([a], [b]) =>
      Number(b === workflow.entryStage) - Number(a === workflow.entryStage) ||
      a.localeCompare(b),
  );
  const parameters = Object.entries(workflow.parameters).sort(
    ([a, x], [b, y]) =>
      Number(y.required) - Number(x.required) || a.localeCompare(b),
  );
  const requiredInputs = Object.values(workflow.inputs).filter(
    (i) => i.required,
  ).length;
  const requiredParameters = parameters.filter(([, v]) => v.required).length;
  const open = location.hash === "#workflow-run-setup";
  return (
    <>
      <article className="library-design-detail library-workflow-detail">
        <LibraryDetailHeading
          title={workflowDisplayName(workflow)}
          kind="Published Workflow"
          description={workflowDescription(workflow)}
          selector={selector}
          identityLabel="workflow version"
          icon="workflow"
          version={
            <WorkflowVersionSelect
              workflow={workflow}
              versions={family.versions}
              onChange={(v) =>
                void navigate(
                  `/catalog/workflows/${encodeURIComponent(workflow.ref.name)}/${encodeURIComponent(v)}${location.search}`,
                  { state: location.state },
                )
              }
            />
          }
          meta={
            numeric ? (
              <WorkflowVersionTag latest={latest} />
            ) : (
              <LibraryTag tone="blue">Published</LibraryTag>
            )
          }
          actions={
            <RefreshButton
              isFetching={refreshing || inventory.isFetching}
              onRefresh={() => {
                refresh();
                void inventory.refetch();
              }}
              size="sm"
            />
          }
        />
        {inventory.isError ? (
          <div className="library-note" data-tone="warning" role="status">
            <p>
              Other published versions could not be loaded. This version remains
              available.
            </p>
            <Button size="sm" onClick={() => void inventory.refetch()}>
              Retry versions
            </Button>
          </div>
        ) : null}
        <div className="library-detail-grid">
          <div className="library-detail-main">
            <section
              aria-label="Inputs and results"
              className="library-contract-pair"
            >
              <OverviewSlots title="Inputs" slots={workflow.inputs} />
              <OverviewSlots
                title="Declared results"
                slots={workflow.outputs}
                output
              />
            </section>
            <section className="library-design-section">
              <header className="library-design-section-header">
                <h3>Stages & agents</h3>
                <span>{plural(stages.length, "declared stage")}</span>
              </header>
              <ol className="library-stages">
                {stages.map(([name, stage]) => (
                  <li className="library-stage-card" key={name}>
                    <span
                      className="library-stage-icon"
                      data-tone={
                        asksOwner(stage)
                          ? "amber"
                          : stage.operation
                            ? "green"
                            : "blue"
                      }
                    >
                      <Icon
                        name={
                          asksOwner(stage)
                            ? "hourglass"
                            : stage.operation
                              ? "settings"
                              : name === workflow.entryStage
                                ? "search"
                                : "workflow"
                        }
                      />
                    </span>
                    <div>
                      <h4>
                        {libraryReadableName(name)}
                        {name === workflow.entryStage ? (
                          <LibraryTag tone="blue">Entry</LibraryTag>
                        ) : null}
                        {asksOwner(stage) ? (
                          <LibraryTag tone="amber">
                            {stage.actionGate?.askHuman
                              ? "Can ask owner"
                              : "Owner question"}
                          </LibraryTag>
                        ) : stage.operation ? (
                          <LibraryTag tone="green">Operation</LibraryTag>
                        ) : null}
                      </h4>
                      <p>{stage.objective}</p>
                      <DecisionTemplate stage={stage} />
                      {stage.operation ? (
                        <span className="library-operation-ref">
                          <ServerOperationLink
                            value={stage.operation.ref}
                            returnLabel={selector}
                            returnPath={exactPath}
                          />
                        </span>
                      ) : (
                        <div className="library-agent-bindings">
                          {Object.entries(stage.agents).map(
                            ([logical, binding]) => (
                              <Link
                                key={logical}
                                className="library-agent-binding"
                                to={agentPath(
                                  binding.template.templateId,
                                  binding.template.version,
                                )}
                                state={{
                                  returnTo: locationDestination({
                                    ...location,
                                    pathname: exactPath,
                                  }),
                                  returnLabel: selector,
                                  returnState: location.state,
                                }}
                              >
                                <Icon name="agent" />
                                <span>
                                  {libraryReadableName(
                                    binding.template.templateId,
                                  )}{" "}
                                  <small>
                                    v{binding.template.version} · {logical}
                                  </small>
                                </span>
                                <span aria-hidden="true">↗</span>
                              </Link>
                            ),
                          )}
                        </div>
                      )}
                      <div className="library-stage-edges">
                        {stage.resultGate && (
                          <span>
                            stop when {stage.resultGate.artifact}.
                            {stage.resultGate.field} ={" "}
                            {JSON.stringify(stage.resultGate.equals)} →{" "}
                            <code>{stage.resultGate.nextStage}</code>
                          </span>
                        )}
                        {stage.actionGate &&
                          Object.entries(stage.actionGate.choices).map(
                            ([alias, target]) => (
                              <span key={alias}>
                                {stage.actionGate?.askHuman
                                  ? "Ask the Run owner"
                                  : `${stage.actionGate?.artifact}.${stage.actionGate?.field} = ${alias}`}{" "}
                                · {target.agent ? "Agent" : "Workflow"}{" "}
                                <code>{target.agent ?? target.workflow}</code> →{" "}
                                <code>{target.nextStage}</code>
                              </span>
                            ),
                          )}
                        {Object.entries(stage.on).flatMap(
                          ([outcome, transition]) =>
                            transition.kind === "next"
                              ? [
                                  <span key={outcome}>
                                    {outcome} →{" "}
                                    <code>{transition.nextStage}</code>
                                  </span>,
                                ]
                              : [],
                        )}
                      </div>
                    </div>
                  </li>
                ))}
              </ol>
              <p className="ui-caption">
                Select an Agent to inspect its instructions and tools.
              </p>
            </section>
            {parameters.length ? (
              <details
                className="library-parameters"
                open={requiredParameters > 0}
              >
                <summary>
                  String parameters{" "}
                  <span>
                    {requiredParameters} required ·{" "}
                    {parameters.length - requiredParameters} optional
                  </span>
                </summary>
                <dl>
                  {parameters.map(([name, slot]) => (
                    <div key={name}>
                      <dt>
                        <code>{name}</code>
                      </dt>
                      <dd>{parameterSummary(slot)}</dd>
                    </div>
                  ))}
                </dl>
              </details>
            ) : null}
            <TechnicalDetails
              summary="Exact input and output contract"
              className="library-design-technical"
            >
              <dl className="library-exact-contract">
                {[
                  ...Object.entries(workflow.inputs).map(([name, slot]) => ({
                    name,
                    slot,
                    kind: "Input",
                    eligibility: undefined,
                  })),
                  ...Object.entries(workflow.outputs).map(([name, slot]) => ({
                    name,
                    slot,
                    kind: "Output",
                    eligibility: projectMaterialLabel(slot),
                  })),
                ].map(({ name, slot, kind, eligibility }) => (
                  <div key={`${kind}:${name}`}>
                    <dt>
                      {kind} <code>{name}</code>
                    </dt>
                    <dd>
                      {slot.required ? "Required" : "Optional"} ·{" "}
                      {slot.mediaTypes.join(", ")}
                      {eligibility ? ` · ${eligibility}` : null}
                    </dd>
                  </div>
                ))}
              </dl>
            </TechnicalDetails>
            <div className="library-design-technical-actions">{children}</div>
          </div>
          <aside
            className="library-context-card library-run-card"
            aria-label="Run this version"
          >
            <span className="library-eyebrow">Run this version</span>
            <h3>Prepare your inputs</h3>
            <p>
              Choose exact material revisions and review parameters before
              starting.
            </p>
            <dl className="library-context-facts">
              <div>
                <dt>Required files</dt>
                <dd>{requiredInputs}</dd>
              </div>
              <div>
                <dt>Required parameters</dt>
                <dd>{requiredParameters}</dd>
              </div>
              <div>
                <dt>Stage attempt time limit</dt>
                <dd>
                  {workflow.stageTimeoutSeconds === undefined
                    ? "Server default"
                    : formatTimeLimit(workflow.stageTimeoutSeconds)}
                </dd>
              </div>
              <div>
                <dt>Declared outputs</dt>
                <dd>{Object.keys(workflow.outputs).length}</dd>
              </div>
            </dl>
            <Button
              variant="primary"
              aria-haspopup="dialog"
              onClick={() =>
                void navigate(
                  {
                    pathname: exactPath,
                    search: location.search,
                    hash: "#workflow-run-setup",
                  },
                  { state: location.state },
                )
              }
            >
              Configure Run <Icon name="arrow-right" />
            </Button>
            <small>Standalone · inputs from your library</small>
          </aside>
        </div>
      </article>
      {open ? (
        <WorkflowRunDrawer
          workflow={workflow}
          onClose={() =>
            void navigate(
              {
                pathname: location.pathname,
                search: location.search,
                hash: "",
              },
              { replace: true, state: location.state },
            )
          }
        >
          {(onSubmittingChange) => (
            <WorkflowRunForm
              workflow={workflow}
              presentation="drawer"
              onSubmittingChange={onSubmittingChange}
            />
          )}
        </WorkflowRunDrawer>
      ) : null}
    </>
  );
}
