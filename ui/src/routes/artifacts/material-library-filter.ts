import type { ArtifactMetadata } from "../../api/artifacts";
import { MATERIAL_GROUP_ORDER, type MaterialGroupKind } from "./kinds";

export type MaterialCategory = "all" | MaterialGroupKind;
export function materialCategory(value: string | null): MaterialCategory {
  return MATERIAL_GROUP_ORDER.includes(value as MaterialGroupKind)
    ? (value as MaterialGroupKind)
    : "all";
}
export function matchingMaterials(
  items: readonly ArtifactMetadata[],
  search: string,
  sort = "recent",
): ArtifactMetadata[] {
  const needle = search.trim().toLowerCase();
  const matches = items.filter((item) => {
    const path = `${item.artifact.namespace}/${item.artifact.name}`;
    const revision = item.artifact.revision;
    const fields = `${path}@${revision} ${path} ${revision} ${item.mediaType} ${item.gitSource?.resolvedCommit ?? ""}`;
    return fields.toLowerCase().includes(needle);
  });
  return matches.sort((a, b) => {
    if (sort === "size") return b.size - a.size;
    if (sort === "name")
      return a.artifact.name.localeCompare(b.artifact.name, "en", {
        numeric: true,
      });
    return Date.parse(b.createdAt) - Date.parse(a.createdAt);
  });
}

/** The key that identifies one exact material in selects and choices. */
export function materialKey(
  material: Pick<ArtifactMetadata, "artifact">,
): string {
  return JSON.stringify([
    material.artifact.namespace,
    material.artifact.name,
    material.artifact.revision,
  ]);
}
