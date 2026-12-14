import type { ArtifactMetadata } from "../../api/artifacts";
import type { WorkflowSummary } from "../../api/workflows";
import {
  artifactAccepts,
  artifactOptionKey,
} from "../../run-drafts/validation";

export interface WorkflowCompatibility {
  workflow: WorkflowSummary;
  candidates: Readonly<Record<string, readonly ArtifactMetadata[]>>;
  preselected: Readonly<Record<string, string>>;
  missingRequiredInputs: readonly string[];
  primaryOutputs: readonly string[];
  compatible: boolean;
  suppressed: boolean;
}

function workflowSelector(workflow: WorkflowSummary): string {
  return `${workflow.ref.name}@${workflow.ref.version}`;
}

function artifactIdentity(metadata: ArtifactMetadata): string {
  return artifactOptionKey(metadata.artifact);
}

export function buildWorkflowCompatibility(
  workflows: readonly WorkflowSummary[],
  artifacts: readonly ArtifactMetadata[],
  material?: ArtifactMetadata,
): WorkflowCompatibility[] {
  const currentArtifacts = artifacts
    .filter((artifact) => artifact.current)
    .sort((left, right) =>
      artifactIdentity(left).localeCompare(artifactIdentity(right)),
    );
  const outputBindings = new Set(
    currentArtifacts
      .filter((artifact) => artifact.artifact.namespace === "outputs")
      .map((artifact) => artifact.artifact.name),
  );

  return [...workflows]
    .map((workflow): WorkflowCompatibility => {
      const candidates: Record<string, readonly ArtifactMetadata[]> = {};
      const preselected: Record<string, string> = {};
      const missingRequiredInputs: string[] = [];
      for (const [slotName, slot] of Object.entries(workflow.inputs ?? {}).sort(
        ([left], [right]) => left.localeCompare(right),
      )) {
        // Project materials cannot satisfy an owner-scoped input such as the
        // optional Nuclei rulepack. Its choices come from Library in Run setup.
        if (slot.sourceScope === "user") {
          candidates[slotName] = [];
          continue;
        }
        const accepted = currentArtifacts.filter((artifact) =>
          artifactAccepts(slot.mediaTypes, artifact),
        );
        candidates[slotName] = accepted;
        if (slot.required && accepted.length === 1) {
          preselected[slotName] = artifactOptionKey(accepted[0]!.artifact);
        }
        if (slot.required && accepted.length === 0) {
          missingRequiredInputs.push(slotName);
        }
      }
      // A shared candidate cannot decide the roles of a comparison.
      const suggested = Object.values(preselected);
      for (const [name, key] of Object.entries(preselected)) {
        if (suggested.indexOf(key) !== suggested.lastIndexOf(key))
          delete preselected[name];
      }
      if (material) {
        const roles = Object.entries(workflow.inputs).filter(
          ([, slot]) =>
            slot.sourceScope !== "user" &&
            artifactAccepts(slot.mediaTypes, material),
        );
        const required = roles.filter(([, slot]) => slot.required);
        const choices = required.length ? required : roles;
        const key = artifactIdentity(material);
        for (const [name] of roles) {
          candidates[name] = [
            material,
            ...candidates[name]!.filter(
              (item) => artifactIdentity(item) !== key,
            ),
          ];
          const index = missingRequiredInputs.indexOf(name);
          if (index >= 0) missingRequiredInputs.splice(index, 1);
          delete preselected[name];
        }
        if (choices.length === 1) preselected[choices[0]![0]] = key;
      }
      const primaryOutputs = Object.entries(workflow.outputs ?? {})
        .filter(([, output]) => output.primary === true)
        .map(([name]) => name)
        .sort();
      const destinations = primaryOutputs.filter(
        (name) => workflow.outputs[name]?.projectMaterial === true,
      );
      const compatible = missingRequiredInputs.length === 0;
      return {
        workflow,
        candidates,
        preselected,
        missingRequiredInputs,
        primaryOutputs,
        compatible,
        suppressed:
          compatible &&
          destinations.length > 0 &&
          destinations.every((name) => outputBindings.has(name)),
      };
    })
    .sort((left, right) =>
      workflowSelector(left.workflow).localeCompare(
        workflowSelector(right.workflow),
      ),
    );
}
