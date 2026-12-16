import { parameterError } from "./parameters";
import type { SharedConfig } from "../api/shared-config";
import {
  ARTIFACT_REVISION_PATTERN,
  ENGAGEMENT_MEDIA_TYPE,
  type ArtifactMetadata,
  type ExactArtifactRef,
} from "../api/artifacts";
import { labelPlacementError } from "../api/audit-labels";
import {
  runMetadataLabelKeyError,
  runMetadataLabelValueError,
  type RunMetadataLabelDraft,
} from "../api/run-metadata-labels";
import {
  canonicalRuntimeLabels,
  RUNTIME_LABEL_LIMIT,
} from "../api/runtime-configuration";
import type { SelectedMaterial } from "./memory";
import type {
  CreateProjectRunRequest,
  WorkflowResource,
} from "../api/workflows";

export const MATERIAL_LIMIT = 32;
interface RunDraftValues {
  materialSets?: Readonly<Record<string, SelectedMaterial[]>>;
  project?: boolean;
  repeat?: boolean;
  runtimeLabels: string[];
  metadataLabels: readonly RunMetadataLabelDraft[];
  parameters: Record<string, string | undefined>;
  artifacts: Record<string, string>;
  artifactReviews: Readonly<Record<string, string>>;
}

interface RunDraftValidation {
  request?: CreateProjectRunRequest;
  errors: Record<string, string>;
}

export function artifactOptionKey(ref: ExactArtifactRef): string {
  return `${ref.namespace}/${ref.name}@${ref.revision}`;
}

export function artifactAccepts(
  accepted: string[],
  metadata: ArtifactMetadata,
): boolean {
  return accepted.includes("*/*") || accepted.includes(metadata.mediaType);
}

export function validateRunDraft(
  workflow: WorkflowResource,
  values: RunDraftValues,
  artifactsForSlot: (
    slot: string,
  ) => ReadonlyMap<string, ArtifactMetadata> | undefined,
  limits: SharedConfig["limits"],
): RunDraftValidation {
  const errors: Record<string, string> = {};
  const runtimeLabels = canonicalRuntimeLabels(values.runtimeLabels);
  if (runtimeLabels === undefined) {
    errors.runtimeLabels = `Runtime labels must be a set of at most ${RUNTIME_LABEL_LIMIT} valid labels without default.`;
  }

  if (values.metadataLabels.length > limits.runMetadataMaxLabels) {
    errors.metadataLabels = `A Run can have at most ${limits.runMetadataMaxLabels} metadata labels.`;
  }
  const metadataLabels: Record<string, string> = {};
  const firstLabelByKey = new Map<string, string>();
  for (const label of values.metadataLabels) {
    const keyError = runMetadataLabelKeyError(label.key, limits);
    const valueError = runMetadataLabelValueError(label.value, limits);
    if (keyError !== undefined) {
      errors[`metadataLabel:${label.id}:key`] = keyError;
    }
    if (valueError !== undefined) {
      errors[`metadataLabel:${label.id}:value`] = valueError;
    }
    if (keyError !== undefined) {
      continue;
    }
    const firstID = firstLabelByKey.get(label.key);
    if (firstID !== undefined) {
      const duplicateError = `Label key ${label.key} is duplicated.`;
      errors[`metadataLabel:${firstID}:key`] = duplicateError;
      errors[`metadataLabel:${label.id}:key`] = duplicateError;
      continue;
    }
    firstLabelByKey.set(label.key, label.id);
    if (valueError === undefined) {
      metadataLabels[label.key] = label.value;
    }
  }
  const sortedMetadataLabels = Object.fromEntries(
    Object.entries(metadataLabels).sort(([left], [right]) =>
      left === right ? 0 : left < right ? -1 : 1,
    ),
  );
  const placementError = labelPlacementError(sortedMetadataLabels);
  if (placementError !== undefined) errors.metadataLabels = placementError;
  const parameters: Record<string, string> = {};
  for (const [name, slot] of Object.entries(workflow.parameters).sort()) {
    const value = values.parameters[name];
    const problem = parameterError(slot, value);
    if (problem) errors[`parameter:${name}`] = problem;
    else if (value !== undefined) parameters[name] = value;
  }

  const inputRefs: Record<string, ExactArtifactRef> = {};
  const sets: Record<string, ExactArtifactRef[]> = {};
  const distinct = new Set<string>();
  for (const name of Object.keys(values.materialSets ?? {})) {
    if (!values.project || !workflow.inputs[name]?.materialSet)
      errors[`artifact:${name}`] =
        "This input cannot accept a Project selection.";
  }
  for (const [name, slot] of Object.entries(workflow.inputs).sort()) {
    const key = values.artifacts[name] ?? "";
    const members = values.materialSets?.[name];
    if (
      slot.materialSet &&
      values.project &&
      !(values.repeat && key && !members)
    ) {
      const selected =
        members ??
        (key ? [{ key, reviewed: values.artifactReviews[name] === key }] : []);
      if (!selected.length && !slot.required && members === undefined) continue;
      if (
        (slot.required && !selected.length) ||
        selected.length > MATERIAL_LIMIT ||
        (members !== undefined && key)
      ) {
        errors[`artifact:${name}`] =
          "Choose between one and 32 materials for this input.";
        continue;
      }
      const refs = new Map<string, ExactArtifactRef>();
      for (const member of selected) {
        const meta = artifactsForSlot(name)?.get(member.key);
        if (
          !meta ||
          !ARTIFACT_REVISION_PATTERN.test(meta.artifact.revision) ||
          !artifactAccepts(slot.mediaTypes, meta) ||
          artifactOptionKey(meta.artifact) !== member.key
        ) {
          errors[`artifact:${name}`] =
            "A selected revision is unavailable or has an incompatible format.";
          continue;
        }
        if (!member.reviewed)
          errors[`artifactReview:${name}`] = "Confirm each selected revision.";
        refs.set(member.key, meta.artifact);
        distinct.add(member.key);
      }
      sets[name] = Array.from(refs.keys())
        .sort()
        .map((k) => refs.get(k)!);
      continue;
    }
    if (key === "") {
      if (slot.required) {
        errors[`artifact:${name}`] =
          "Choose a revision for this required input.";
      }
      continue;
    }
    const metadata = artifactsForSlot(name)?.get(key);
    if (metadata === undefined) {
      errors[`artifact:${name}`] =
        "The selected revision is no longer in the loaded list.";
      continue;
    }
    if (
      !artifactAccepts(
        slot.materialSet ? ["application/json"] : slot.mediaTypes,
        metadata,
      )
    ) {
      errors[`artifact:${name}`] =
        `Media type ${metadata.mediaType} is not accepted by this input.`;
      continue;
    }
    if (values.artifactReviews[name] !== key) {
      errors[`artifactReview:${name}`] =
        "Review and confirm this exact revision for this input.";
      continue;
    }
    inputRefs[name] = metadata.artifact;
    if (
      !slot.materialSet &&
      slot.sourceScope !== "user" &&
      metadata.mediaType !== ENGAGEMENT_MEDIA_TYPE
    )
      distinct.add(key);
  }
  const setNames = Object.keys(sets);
  if (distinct.size > MATERIAL_LIMIT || setNames.length > MATERIAL_LIMIT) {
    for (const slot of setNames)
      errors[`artifact:${slot}`] =
        "Choose at most 32 distinct materials across all inputs.";
  }

  if (Object.keys(errors).length > 0 || runtimeLabels === undefined) {
    return { errors };
  }
  return {
    errors,
    request: {
      workflow: `${workflow.ref.name}@${workflow.ref.version}`,
      runtimeLabels,
      ...(Object.keys(sortedMetadataLabels).length === 0
        ? {}
        : { labels: sortedMetadataLabels }),
      parameters,
      artifacts: inputRefs,
      ...(Object.keys(sets).length ? { materialSets: sets } : {}),
    },
  };
}
