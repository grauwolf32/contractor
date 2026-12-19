import { Link } from "react-router";

import type { RuntimeLabelBinding } from "../../api/operations";
import type { WorkflowResource } from "../../api/workflows";
import type { mcpConnectionCoverage } from "./mcp-coverage";
import { Button, Field, TechnicalDetails } from "../../ui";
import { runDraftDestination } from "../../run-drafts/destination";
import type { RunDraftIdentity } from "../../run-drafts/memory";

const EFFECT_LABELS = {
  "planner.telemetry": "planning telemetry",
  "worker.telemetry": "tool telemetry",
  "worker.httpProxy": "network proxy settings",
  "worker.caido": "Caido access",
  "worker.interactsh": "callback service access",
  "worker.llmGateway.gateway": "the model route",
  "worker.llmGateway.credential": "the model credential reference",
};

export function MCPConnections({
  requirements,
  draftIdentity,
  selected,
  bindings,
  coverage,
  onChange,
  onRetry,
}: {
  requirements: WorkflowResource["mcpRequirements"];
  draftIdentity: RunDraftIdentity;
  selected: readonly string[];
  bindings: readonly RuntimeLabelBinding[];
  coverage: ReturnType<typeof mcpConnectionCoverage>;
  onChange: (update: (current: string[]) => string[]) => void;
  onRetry: () => void;
}) {
  if (!requirements.required) return null;
  const choices = bindings.filter(
    (binding) =>
      binding.label !== "default" && binding.summary.mcp.state !== "absent",
  );
  const selectedChoices = choices.filter((binding) =>
    selected.includes(binding.label),
  );
  const value =
    selectedChoices.length > 1
      ? "selected:"
      : (selectedChoices[0]?.label ?? "");
  return (
    <section
      className="run-draft-section mcp-connection"
      aria-label="External tools"
    >
      <h3>External tools</h3>
      <p>{coverage.message}</p>
      {coverage.state === "unavailable" && (
        <Button onClick={onRetry}>Reload connection choices</Button>
      )}
      <Field label="Tool connection">
        {(control) => (
          <select
            {...control}
            value={value}
            disabled={coverage.state === "loading"}
            onChange={(event) => {
              const label = event.target.value;
              const replaced = new Set(choices.map((binding) => binding.label));
              onChange((current) =>
                [
                  ...current.filter((item) => !replaced.has(item)),
                  ...(label === "" ? [] : [label]),
                ].sort(),
              );
            }}
          >
            <option value="">Use inherited settings</option>
            {selectedChoices.length > 1 && (
              <option value="selected:" disabled>
                Review selected labels
              </option>
            )}
            {choices.map((binding) => (
              <option key={binding.label} value={binding.label}>
                {binding.label}
                {binding.summary.mcp.state === "clear"
                  ? " · clears connection"
                  : ""}
              </option>
            ))}
          </select>
        )}
      </Field>
      <p className="ui-caption">
        Availability and tool permissions are checked when the Run starts.
      </p>
      {selectedChoices.map(
        (binding) =>
          binding.summary.otherSections.length > 0 && (
            <p className="ui-caption" key={binding.label}>
              The {binding.label} profile also changes{" "}
              {binding.summary.otherSections
                .map((section) => EFFECT_LABELS[section])
                .join(", ")}
              . Choosing another connection removes this profile and those
              effects.
            </p>
          ),
      )}
      <Link
        to="/operations/configuration?setup=mcp"
        state={{ returnTo: runDraftDestination(draftIdentity) }}
      >
        Set up a connection in Operations
      </Link>
      <TechnicalDetails description="Required functions and consumers">
        <ul>
          {requirements.consumers.map((consumer) => (
            <li key={`${consumer.stage}/${consumer.logicalAgent}`}>
              <code>
                {consumer.stage}/{consumer.logicalAgent}
              </code>
              : {consumer.tools.join(", ")}
            </li>
          ))}
        </ul>
        {requirements.truncated && (
          <p>
            {requirements.totalConsumers - requirements.consumers.length} more
            consumers require the same Run connection.
          </p>
        )}
      </TechnicalDetails>
    </section>
  );
}
