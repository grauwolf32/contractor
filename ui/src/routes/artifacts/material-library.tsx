import { useState, type ReactNode } from "react";
import type { ArtifactMetadata } from "../../api/artifacts";
import { Icon } from "../../app/icon";
import { Button, EmptyState, FilterChips } from "../../ui";
import { type MaterialCategory } from "./material-library-filter";
import {
  MATERIAL_GROUP_LABELS,
  MATERIAL_GROUP_ORDER,
  type MaterialGroup,
} from "./kinds";

const CATEGORY_LABELS = {
  ...MATERIAL_GROUP_LABELS,
  all: "All",
  api: "API specs",
  http: "HTTP",
};

/** Counts and search explicitly describe the loaded page, never unseen material. */
export function MaterialLibraryFilters({
  groups,
  category,
  search,
  partial,
  namespace,
  namespaceForm,
  namespaceItems,
  onNamespace,
  sort,
  onSort,
  onCategory,
  onSearch,
}: {
  groups: readonly MaterialGroup[];
  category: MaterialCategory;
  namespace: string | undefined;
  namespaceForm: ReactNode;
  namespaceItems: readonly ArtifactMetadata[];
  onNamespace: (value: string | undefined) => void;
  sort: string;
  onSort: (value: string) => void;
  search: string;
  partial: boolean;
  onCategory: (value: MaterialCategory) => void;
  onSearch: (value: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const namespaces = Array.from(
    new Set(namespaceItems.map((item) => item.artifact.namespace)),
  ).sort();
  const categories: MaterialCategory[] = ["all", ...MATERIAL_GROUP_ORDER];
  const count = (kind: MaterialCategory) =>
    kind === "all"
      ? groups.reduce((sum, group) => sum + group.items.length, 0)
      : (groups.find((group) => group.kind === kind)?.items.length ?? 0);
  return (
    <div className="materials-library-filters">
      <label className="materials-search">
        <Icon name="search" size={17} />
        <span className="ui-visually-hidden">
          {partial ? "Search this page" : "Search materials"}
        </span>
        <input
          type="search"
          placeholder={partial ? "Search this page" : "Search materials"}
          value={search}
          onChange={(event) => onSearch(event.target.value)}
        />
      </label>
      <button
        type="button"
        className="materials-filter-disclosure"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <Icon name="projects" size={14} />
        <span>{namespace ?? "All namespaces"}</span>
        <Icon name="chevron-down" size={13} />
      </button>

      <label className="materials-sort">
        <Icon name="sort" size={14} />
        <select
          aria-label="Sort materials"
          value={sort}
          onChange={(event) => onSort(event.target.value)}
        >
          <option value="recent">Newest first</option>
          <option value="name">Name A–Z</option>
          <option value="size">Largest first</option>
        </select>
      </label>
      {open && (
        <div className="materials-ns-picker">
          {namespace && (
            <Button size="sm" onClick={() => onNamespace(undefined)}>
              Show all namespaces
            </Button>
          )}
          {namespaces
            .filter((n) => n !== namespace)
            .map((n) => (
              <button type="button" key={n} onClick={() => onNamespace(n)}>
                {n}
              </button>
            ))}
          {namespaceForm}
          <small>Enter any namespace to include historical files.</small>
        </div>
      )}
      <FilterChips
        label="Material category"
        value={category}
        onChange={onCategory}
        options={categories
          .map((kind) => ({
            value: kind,
            label: CATEGORY_LABELS[kind],
            count: count(kind),
          }))
          .filter(
            ({ value, count }) =>
              value === "all" || value === category || count > 0,
          )}
      />
    </div>
  );
}

export function NoMatchingMaterials({ onClear }: { onClear: () => void }) {
  return (
    <EmptyState title="No matching materials">
      <p>Try another name or category.</p>
      <Button size="sm" onClick={onClear}>
        Clear filters
      </Button>
    </EmptyState>
  );
}
