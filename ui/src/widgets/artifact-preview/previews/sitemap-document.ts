import { parseDocument } from "yaml";
import type { components } from "../../../api/generated/public";
import { conformsTo } from "../../../api/contract";
import { MAXIMUM_PREVIEW_BYTES } from "../../../api/artifacts";

export type SitemapDocument = components["schemas"]["SitemapDocument"];

export function readSitemapJSON(source: string): unknown {
  if (new TextEncoder().encode(source).length > MAXIMUM_PREVIEW_BYTES)
    return undefined;
  try {
    const value: unknown = JSON.parse(source);
    // JSON syntax alone silently accepts repeated members. Match the existing
    // HTTP material reader's duplicate-key check before interpreting content.
    if (
      parseDocument(source, { uniqueKeys: true, prettyErrors: false }).errors
        .length
    )
      return undefined;
    return value;
  } catch {
    return undefined;
  }
}

/** Present the persisted public contract; do not reconstruct domain identities. */
export function readSitemapDocument(value: unknown) {
  if (value === undefined || !conformsTo("SitemapDocument", value))
    return undefined;
  const document = value as SitemapDocument;
  // Ambiguous identities cannot support truthful selection. Identity
  // calculation and the other domain invariants remain with the publisher.
  const groups = new Set(document.groups.map((group) => group.id));
  const members = new Set<string>();
  for (const group of document.groups) {
    for (const member of group.members) {
      if (members.has(member.id)) return undefined;
      members.add(member.id);
    }
  }
  if (
    groups.size !== document.groups.length ||
    new Set(document.sources.map((source) => source.provenance.sourceId))
      .size !== document.sources.length
  )
    return undefined;
  return { document, groups, members };
}

export function parseSitemapDocument(
  source: string,
): SitemapDocument | undefined {
  return readSitemapDocument(readSitemapJSON(source))?.document;
}
