import { useQuery } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";
import { StageMaterials } from "./data-flow";
import { Link, useLocation } from "react-router";

import type { components } from "../../api/generated/public";
import { usePublicAPI } from "../../api/context";
import { agentPath } from "../../api/agents";
import { queryKeys } from "../../api/query-keys";
import {
  CONFIG_NAME_PATTERN,
  CONFIG_VERSION_PATTERN,
  getWorkflow,
  type WorkflowResource,
} from "../../api/workflows";
import { ErrorNotice } from "../../app/error-notice";
import { compactDigest, plural } from "../../app/format";
import { QueryView } from "../../app/query-view";
import { ButtonLink, Facts, TechnicalDetails } from "../../ui";
import { artifactDetailPath } from "../../app/artifact-path";
import { ServerOperationLink } from "../catalog/operation-link";
import { locationDestination } from "../catalog/navigation";
import { ConsumerConfigList } from "./consumer-config";
import { WorkflowOverview } from "./overview";
import { workflowSelector } from "./presentation";

type SuccessTransition = components["schemas"]["WorkflowSucceededTransition"];
type FailureTransition = components["schemas"]["WorkflowFailureTransition"];

function TerminalTransition({
  transition,
}: {
  transition:
    components["schemas"]["WorkflowNextOrFailTransition"] | SuccessTransition;
}): ReactNode {
  if (transition.kind === "next") {
    return (
      <span>
        next → <code>{transition.nextStage}</code>
      </span>
    );
  }
  return <span>{transition.kind}</span>;
}

function FailureTransitionView({
  transition,
}: {
  transition: FailureTransition;
}): ReactNode {
  if (transition.kind === "retry") {
    return (
      <span>
        retry up to {plural(transition.maxAttempts, "attempt")}, then{" "}
        <TerminalTransition transition={transition.then} />
      </span>
    );
  }
  if (transition.kind === "escalate") {
    return (
      <div className="workflow-escalation">
        <span>
          escalate up to {plural(transition.maxAttempts, "attempt")} using{" "}
          inline execution settings, then{" "}
          <TerminalTransition transition={transition.then} />
        </span>
        <ConsumerConfigList
          config={transition.executionConfig.effective}
          workerLabel={(name) => `Agent ${name}`}
          className="workflow-consumer-list"
        />
      </div>
    );
  }
  return <TerminalTransition transition={transition} />;
}

function StageContract({
  name,
  workflow,
}: {
  name: string;
  workflow: WorkflowResource;
}) {
  const location = useLocation();
  const stage = workflow.stages[name];
  const [expanded, setExpanded] = useState(name === workflow.entryStage);
  if (stage === undefined) {
    return null;
  }
  return (
    <details
      className="workflow-stage"
      open={expanded}
      onToggle={(event) => {
        if (event.target === event.currentTarget)
          setExpanded(event.currentTarget.open);
      }}
    >
      <summary>
        <span className="workflow-stage-name">
          <code>{name}</code>
          {name === workflow.entryStage ? (
            <span className="workflow-entry-label">Entry</span>
          ) : null}
        </span>
        <span className="ui-caption">
          {stage.operation
            ? `Server · ${stage.operation.ref}`
            : `${stage.planner?.plannerId}@${stage.planner?.version} · ${plural(Object.keys(stage.agents).length, "logical Worker")}`}
        </span>
      </summary>
      {expanded && (
        <div className="workflow-stage-body">
          <div>
            <h4>Objective</h4>
            <p>{stage.objective}</p>
          </div>
          <Facts
            layout="list"
            size="sm"
            className="workflow-stage-facts"
            items={
              stage.operation
                ? [
                    {
                      term: "Server operation",
                      value: (
                        <ServerOperationLink
                          value={stage.operation.ref}
                          returnLabel={workflowSelector(workflow)}
                          returnPath={`/catalog/workflows/${encodeURIComponent(workflow.ref.name)}/${encodeURIComponent(workflow.ref.version)}`}
                        />
                      ),
                    },
                  ]
                : [
                    {
                      term: "Planner",
                      value: (
                        <code>
                          {stage.planner?.plannerId}@{stage.planner?.version}
                        </code>
                      ),
                    },
                    {
                      term: "Instructions",
                      value: (
                        <>
                          <code>{stage.instructions?.ref}</code>
                          <small title={stage.instructions?.digest ?? ""}>
                            {compactDigest(stage.instructions?.digest ?? "")}
                          </small>
                        </>
                      ),
                    },
                    {
                      term: "Planner context",
                      value:
                        stage.plannerContextManagement?.strategy ===
                        "compact@1" ? (
                          <>
                            Compacted after{" "}
                            {Math.round(
                              stage.plannerContextManagement
                                .contextWindowRatio * 100,
                            )}
                            % of the context window, keeping{" "}
                            {stage.plannerContextManagement.keepRecentGroups}{" "}
                            recent steps, at most{" "}
                            {stage.plannerContextManagement.maxCompactions}{" "}
                            times
                          </>
                        ) : (
                          "Kept whole"
                        ),
                    },
                  ]
            }
          />
          <StageMaterials stage={stage} outputs={workflow.outputs} />
          {!stage.operation && (
            <div>
              <h4>Logical Workers</h4>
              <p>Worker session · {stage.session}</p>
              <ul className="workflow-agent-list">
                {Object.entries(stage.agents)
                  .sort(([left], [right]) => left.localeCompare(right))
                  .map(([logicalName, binding]) => (
                    <li key={logicalName}>
                      <strong>{logicalName}</strong>
                      <Link
                        to={agentPath(
                          binding.template.templateId,
                          binding.template.version,
                        )}
                        state={{
                          returnTo: locationDestination(location),
                          returnLabel: workflowSelector(workflow),
                          returnState: location.state,
                        }}
                      >
                        {binding.template.templateId}@{binding.template.version}
                      </Link>
                      <span>
                        Materials · <code>{binding.namespace}</code>
                      </span>
                      <span>
                        Memory ·{" "}
                        <code>
                          {binding.memoryNamespace ?? binding.namespace}
                        </code>{" "}
                        {binding.memoryNamespace
                          ? "(explicit)"
                          : "(defaults to materials)"}
                      </span>
                      {(binding.skills ?? []).length === 0 ? (
                        <span className="muted-copy">No global Skills</span>
                      ) : (
                        <span className="workflow-skill-links">
                          Skills:{" "}
                          {(binding.skills ?? []).map((skill) => (
                            <Link
                              key={`${skill.namespace}/${skill.name}`}
                              to={artifactDetailPath(
                                { kind: "user" },
                                {
                                  namespace: skill.namespace,
                                  name: skill.name,
                                },
                              )}
                            >
                              {skill.namespace}/{skill.name}
                            </Link>
                          ))}
                        </span>
                      )}
                    </li>
                  ))}
              </ul>
            </div>
          )}
          {!stage.operation && (
            <div>
              <h4>Resolved base execution config</h4>
              <ConsumerConfigList
                config={stage.executionConfig}
                workerLabel={(name) => `Agent ${name}`}
                className="workflow-consumer-list"
              />
            </div>
          )}
          <div>
            <h4>Scheduler transitions</h4>
            <Facts
              layout="list"
              size="sm"
              className="workflow-stage-facts"
              items={[
                ...(stage.resultGate
                  ? [
                      {
                        term: "repeat stop",
                        value: (
                          <span>
                            <code>
                              {stage.resultGate.artifact}.
                              {stage.resultGate.field}
                            </code>{" "}
                            = {JSON.stringify(stage.resultGate.equals)} →{" "}
                            <code>{stage.resultGate.nextStage}</code>
                          </span>
                        ),
                      },
                    ]
                  : []),
                ...(stage.actionGate
                  ? Object.entries(stage.actionGate.choices).map(
                      ([choice, target]) => ({
                        term: stage.actionGate?.askHuman
                          ? "Ask the Run owner"
                          : `${stage.actionGate?.artifact}.${stage.actionGate?.field} = ${choice}`,
                        value: (
                          <span>
                            {target.agent ? "Agent" : "Workflow"}{" "}
                            <code>{target.agent ?? target.workflow}</code> →{" "}
                            <code>{target.nextStage}</code>
                          </span>
                        ),
                      }),
                    )
                  : [
                      {
                        term: "succeeded",
                        value: (
                          <TerminalTransition transition={stage.on.succeeded} />
                        ),
                      },
                    ]),
                {
                  term: "failed",
                  value: <FailureTransitionView transition={stage.on.failed} />,
                },
                {
                  term: "interrupted",
                  value: (
                    <FailureTransitionView transition={stage.on.interrupted} />
                  ),
                },
                ...(stage.on.conflict
                  ? [
                      {
                        term: "conflict",
                        value: (
                          <FailureTransitionView
                            transition={stage.on.conflict}
                          />
                        ),
                      },
                    ]
                  : []),
              ]}
            />
          </div>
        </div>
      )}
    </details>
  );
}

export function WorkflowDetailRoute({
  name,
  version,
}: {
  name: string;
  version: string;
}) {
  const api = usePublicAPI();
  const valid =
    CONFIG_NAME_PATTERN.test(name) && CONFIG_VERSION_PATTERN.test(version);
  const query = useQuery({
    queryKey: queryKeys.workflows.detail(name, version),
    queryFn: ({ signal }) => getWorkflow(api, name, version, signal),
    enabled: valid,
  });
  return (
    <div className="ui-stack workflow-overview-page">
      {valid ? (
        <QueryView
          query={query}
          loading={
            <p className="ui-caption" role="status">
              Loading Workflow contract…
            </p>
          }
        >
          {(workflow) => (
            <WorkflowOverview
              key={workflowSelector(workflow)}
              workflow={workflow}
              refreshing={query.isFetching}
              refresh={() => void query.refetch()}
            >
              <ButtonLink to="/catalog/studio?kind=Workflow">
                Open Node Studio
              </ButtonLink>
              <TechnicalDetails
                summary="Agents, execution settings and transitions"
                className="workflow-technical-details"
              >
                <div className="ui-stack">
                  <p className="ui-caption">
                    These mappings describe possible routes. A Run shows which
                    materials arrived. Roles can share notes in the same Run
                    when their Memory names match and their Agent templates
                    allow the relevant Memory tools.
                  </p>
                  {Object.keys(workflow.stages)
                    .sort()
                    .map((stageName) => (
                      <StageContract
                        key={stageName}
                        name={stageName}
                        workflow={workflow}
                      />
                    ))}
                </div>
              </TechnicalDetails>
            </WorkflowOverview>
          )}
        </QueryView>
      ) : (
        <ErrorNotice error={new Error("Workflow route is invalid")} />
      )}
    </div>
  );
}
