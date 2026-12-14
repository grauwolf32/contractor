import type { WorkflowSummary } from "../../api/workflows";
import { libraryReadableName } from "../catalog/presentation";

// Display copy only. Exact selectors and published contracts still own execution.
const actions = new Map<string, [string, string]>([
  [
    "openapi-from-workspace",
    ["Generate OpenAPI", "Build an API specification from source code."],
  ],
  [
    "openapi-from-workspace-streamline",
    [
      "Generate OpenAPI in steps",
      "Build an API specification from a source workspace in stages.",
    ],
  ],
  [
    "openapi-from-analysis",
    [
      "Generate OpenAPI from analysis",
      "Turn existing analysis materials into an API specification.",
    ],
  ],
  [
    "openapi-from-materials",
    [
      "Generate OpenAPI from materials",
      "Build an API specification from selected project materials.",
    ],
  ],
  [
    "likec4-from-workspace",
    [
      "Generate a LikeC4 model",
      "Describe the architecture of a source workspace.",
    ],
  ],
  [
    "likec4-from-workspace-streamline",
    [
      "Generate a LikeC4 model in steps",
      "Build an architecture model from source code in stages.",
    ],
  ],
  [
    "likec4-from-analysis",
    [
      "Generate LikeC4 from analysis",
      "Turn existing analysis materials into an architecture model.",
    ],
  ],
  [
    "openapi-diff",
    [
      "Compare API specifications",
      "Compare operations in two OpenAPI documents and produce a change report.",
    ],
  ],
  [
    "source-diff",
    [
      "Compare source archives",
      "Show changes between two versions of source code.",
    ],
  ],
  [
    "audit-report-diff",
    ["Compare check reports", "Review differences between two check reports."],
  ],
  [
    "artifact-text-diff",
    ["Compare text files", "Show line changes between two text materials."],
  ],
  [
    "artifact-copy",
    ["Copy a material", "Save a copy of the selected revision as a result."],
  ],
  [
    "artifact-manifest",
    ["List materials", "Produce a manifest of the selected inputs."],
  ],
  [
    "artifact-archive",
    ["Create an archive", "Package selected materials into an archive."],
  ],
  [
    "document-compose-materials",
    [
      "Assemble Markdown from a selection",
      "Include only Markdown files, ordered by source name and revision.",
    ],
  ],
  [
    "document-compose",
    [
      "Combine documents",
      "Join text materials into one document in the selected order.",
    ],
  ],
  [
    "document-merge-json",
    [
      "Merge JSON by field",
      "Use for JSON objects. Merge independent field edits and review the patch.",
    ],
  ],
  [
    "document-merge",
    [
      "Merge document revisions",
      "Merge edits by line against a common base document.",
    ],
  ],
  [
    "document-apply",
    [
      "Apply document changes",
      "Apply a previous result to the current document and report the outcome.",
    ],
  ],
  [
    "document-rebase",
    [
      "Rebase document changes",
      "Adapt a previous edit to a newer document revision.",
    ],
  ],
  [
    "material-set-merge",
    ["Combine material sets", "Merge selected materials into a single set."],
  ],
  [
    "workspace-overlay-merge",
    [
      "Merge workspace changes",
      "Combine workspace edits into a single result.",
    ],
  ],
]);

export function workflowDisplayName(workflow: WorkflowSummary): string {
  return (
    workflow.presentation?.displayName ??
    actions.get(workflow.ref.name)?.[0] ??
    libraryReadableName(workflow.ref.name)
  );
}

export function workflowDescription(workflow: WorkflowSummary): string {
  const description =
    workflow.presentation?.description ?? actions.get(workflow.ref.name)?.[1];
  if (description) return description;
  const results = Object.entries(workflow.outputs)
    .filter(([, slot]) => slot.primary)
    .map(([name]) => libraryReadableName(name));
  return results.length ? `Primary results · ${results.join(", ")}` : "";
}

/** Describes the output declaration, independent of any publication attempt. */
export function projectMaterialLabel(
  slot: WorkflowSummary["outputs"][string],
): string {
  return slot.projectMaterial === true ? "Eligible for project" : "Run only";
}

export function workflowSelector(workflow: WorkflowSummary): string {
  return `${workflow.ref.name}@${workflow.ref.version}`;
}
