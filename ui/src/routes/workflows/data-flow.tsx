import type { WorkflowResource } from "../../api/workflows";
import { Facts } from "../../ui";

type Stage = WorkflowResource["stages"][string];

export function StageMaterials({
  stage,
  outputs,
}: {
  stage: Stage;
  outputs: WorkflowResource["outputs"];
}) {
  const items = [
    ...Object.entries(stage.contextArtifacts).map(([alias, input]) => ({
      term: `Input · ${input.required ? "required" : "optional"} · ${alias}`,
      value: (
        <code>
          {input.namespace}/{input.name} → {alias}
        </code>
      ),
    })),
    ...Object.entries(stage.resultArtifacts).map(([name, slot]) => ({
      term: `Result · ${slot.required ? "required" : "optional"} · ${name}`,
      value: (
        <code>
          {slot.from
            ? `${slot.from.namespace}/${slot.from.name}`
            : "Workspace export"}{" "}
          → {name}
        </code>
      ),
    })),
    // Contract keys are Workflow output slots. Read the mapping in the
    // direction the material travels, including many names for one result.
    ...Object.entries(stage.workflowOutputs).map(([output, result]) => ({
      term: `Workflow output · ${output}`,
      value: (
        <>
          <code>
            {result} → outputs/{output}
          </code>
          <small>
            {outputs[output]?.projectMaterial
              ? "Eligible for Project publication"
              : "Run output only"}
          </small>
        </>
      ),
    })),
  ];
  if (!items.length) return null;
  return (
    <div>
      <h4>Material flow</h4>
      <Facts
        layout="list"
        size="sm"
        className="workflow-stage-facts"
        items={items}
      />
    </div>
  );
}
