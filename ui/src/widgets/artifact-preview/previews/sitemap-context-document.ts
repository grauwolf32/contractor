import { dereference, validate, type Schema } from "@cfworker/json-schema";
import common from "../../../../../api/v1alpha1/common.schema.json";
import wire from "../../../../../api/v1alpha1/project-sitemap.schema.json";
import type { components } from "../../../api/generated/public";
import { readSitemapDocument, readSitemapJSON } from "./sitemap-document";

const lookup = dereference(common as Schema);
dereference(wire as Schema, lookup);
const selection = wire.$defs.SitemapSnapshotRequest.properties.selection;
const envelope: Schema = {
  type: "object",
  additionalProperties: false,
  required: ["schema", "source", "selection", "inputs", "document"],
  properties: {
    schema: { const: "project-sitemap-context@1" },
    source: { $ref: `${wire.$id}#/$defs/ExactArtifactRef` },
    selection: {
      $ref: `${wire.$id}#/$defs/SitemapSnapshotRequest/properties/selection`,
    },
    inputs: {
      type: "array",
      maxItems:
        common.$defs.projectSitemapPolicy.properties.snapshotInputs.maxItems,
      items: { $ref: `${wire.$id}#/$defs/SitemapExactArtifact` },
    },
    document: { type: "object" },
  },
};

export interface SitemapContextSummary {
  revision: string;
  groups: number;
  members: number;
  inputs: number;
}

// The stored selection and the embedded document must agree. Keep the
// renderer independent of file identifiers, locations and evidence.
export function parseSitemapContext(
  source: string,
): SitemapContextSummary | undefined {
  const value = readSitemapJSON(source);
  if (
    value === undefined ||
    !validate(value, envelope, "2020-12", lookup, true).valid
  )
    return undefined;
  const snapshot = value as {
    source: components["schemas"]["ExactArtifactRef"];
    inputs: components["schemas"]["SitemapExactArtifact"][];
    selection: { revision: string; groups?: string[]; members?: string[] };
    document: unknown;
  };
  const { namespace, name, revision } = snapshot.source;
  const { groups = [], members = [] } = snapshot.selection;
  const ids = [...groups, ...members];
  if (
    namespace !== "sitemap" ||
    name !== "map" ||
    revision === "absent" ||
    revision !== snapshot.selection.revision ||
    ids.length === 0 ||
    ids.length > selection.properties.groups.maxItems ||
    new Set(ids).size !== ids.length
  )
    return undefined;
  const files = new Set<string>();
  for (const { ref, mediaType, sizeBytes } of snapshot.inputs) {
    const key = JSON.stringify([ref.namespace, ref.name, ref.revision]);
    if (files.has(key) || (sizeBytes !== undefined && mediaType === undefined))
      return undefined;
    files.add(key);
  }
  const saved = readSitemapDocument(snapshot.document);
  if (
    !saved ||
    groups.some((id) => !saved.groups.has(id)) ||
    members.some((id) => !saved.members.has(id))
  )
    return undefined;
  return {
    revision,
    groups: saved.groups.size,
    members: saved.members.size,
    inputs: snapshot.inputs.length,
  };
}
