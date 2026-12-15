import type { RefObject } from "react";
import { useLocation, useNavigate } from "react-router";

import {
  ARTIFACT_NAME_PATTERN,
  ARTIFACT_PAGE_SIZE,
  ARTIFACT_REVISION_PATTERN,
  type ExactArtifactRef,
} from "../../api/artifacts";
import { artifactDetailPath } from "../../app/artifact-path";
import { ContextLink } from "../../app/context-navigation";
import { formatBytes } from "../../app/format";
import { Icon } from "../../app/icon";
import { locationDestination } from "../../app/navigation";
import { IconButton, ListSection } from "../../ui";
import {
  MATERIAL_GROUP_LABELS,
  type MaterialGroup,
  type MaterialGroupKind,
} from "../artifacts/kinds";
import { MaterialRow } from "../artifacts/material-row";
import "./material-group.css";

/** Keep just one filtered page of exact references in this history entry. */
interface GroupSnapshot {
  projectId: string;
  kind: MaterialGroupKind;
  partial: boolean;
  refs: ExactArtifactRef[];
}

export function MaterialGroupSection({
  projectId,
  group,
  partial,
  browsingAll,
}: {
  projectId: string;
  group: MaterialGroup;
  partial: boolean;
  browsingAll: boolean;
}) {
  const { kind, label, items } = group;
  const location = useLocation();
  const navigate = useNavigate();
  const path = locationDestination(location);
  const folds = location.state?.materialFolds;
  const overrides = folds?.path === path ? folds.open : undefined;
  const hasGroup = items.length > 1;
  const expanded =
    !hasGroup || (overrides?.[kind] ?? !(browsingAll && kind === "http"));
  const scope = { kind: "project", id: projectId } as const;
  const snapshot: GroupSnapshot = {
    projectId,
    kind,
    partial,
    refs: items.map((item) => item.artifact),
  };
  const context = hasGroup ? { materialGroup: snapshot } : undefined;

  function toggle() {
    void navigate(path, {
      replace: true,
      preventScrollReset: true,
      state: {
        ...location.state,
        materialFolds: { path, open: { ...overrides, [kind]: !expanded } },
      },
    });
  }

  return (
    <div
      className="materials-collection"
      data-kind={kind}
      data-folded={!expanded || undefined}
    >
      <ListSection
        title={
          hasGroup ? (
            <button
              type="button"
              className="materials-collection-toggle"
              aria-expanded={expanded}
              onClick={toggle}
            >
              <Icon
                name={expanded ? "chevron-down" : "chevron-right"}
                size={14}
              />
              {label}
            </button>
          ) : (
            label
          )
        }
        count={items.length}
        aside={
          <>
            {partial && <span>on this page</span>}
            {!expanded && (
              <span className="materials-group-size">
                {formatBytes(items.reduce((sum, item) => sum + item.size, 0))}
              </span>
            )}
            {hasGroup && (
              <ContextLink
                className="materials-view-group"
                aria-label={`View group: ${label}`}
                to={artifactDetailPath(scope, items[0]!.artifact)}
                contextState={context}
                returnLabel="Materials"
              >
                <Icon name="layers" size={15} /> View group
                <Icon name="arrow-right" size={14} />
              </ContextLink>
            )}
          </>
        }
        titleAs="h3"
      >
        {expanded &&
          items.map((item) => (
            <MaterialRow
              key={`${item.artifact.namespace}/${item.artifact.name}`}
              item={item}
              returnLabel="Materials"
              previewOnOpen
              contextState={context}
              to={artifactDetailPath(scope, item.artifact)}
            />
          ))}
      </ListSection>
    </div>
  );
}

function isGroup(value: unknown): value is GroupSnapshot {
  if (!value || typeof value !== "object") return false;
  const group = value as Partial<GroupSnapshot>;
  return (
    typeof group.projectId === "string" &&
    typeof group.kind === "string" &&
    Object.hasOwn(MATERIAL_GROUP_LABELS, group.kind) &&
    typeof group.partial === "boolean" &&
    Array.isArray(group.refs) &&
    group.refs.length > 1 &&
    group.refs.length <= ARTIFACT_PAGE_SIZE &&
    group.refs.every(
      (ref) =>
        typeof ref?.namespace === "string" &&
        ARTIFACT_NAME_PATTERN.test(ref.namespace) &&
        typeof ref.name === "string" &&
        ARTIFACT_NAME_PATTERN.test(ref.name) &&
        typeof ref.revision === "string" &&
        ARTIFACT_REVISION_PATTERN.test(ref.revision),
    )
  );
}

export type GroupControl = "previous" | "choose" | "next";

/** The URL always identifies one independently readable revision. */
export function MaterialGroupNavigation({
  projectId,
  current,
  pendingFocusRef,
}: {
  projectId: string;
  current: ExactArtifactRef;
  pendingFocusRef: RefObject<GroupControl | null>;
}) {
  const { state } = useLocation();
  const navigate = useNavigate();
  const group: unknown = state?.materialGroup;
  if (!isGroup(group) || group.projectId !== projectId) return null;
  const { refs, kind, partial } = group;
  const index = refs.findIndex(
    (ref) =>
      ref.namespace === current.namespace &&
      ref.name === current.name &&
      ref.revision === current.revision,
  );
  if (index < 0) return null;
  function restoreFocus(control: GroupControl) {
    return (el: HTMLElement | null) => {
      if (el && pendingFocusRef.current === control) {
        pendingFocusRef.current = null;
        el.focus({ preventScroll: true });
      }
    };
  }
  function show(next: number, control: GroupControl) {
    const ref = refs[next];
    if (!ref || next === index) return;
    pendingFocusRef.current =
      next === 0 || next === refs.length - 1 ? "choose" : control;
    void navigate(artifactDetailPath({ kind: "project", id: projectId }, ref), {
      state,
      replace: true,
    });
  }
  return (
    <nav className="materials-group-reader" aria-label="Material group">
      <span className="materials-group-label">
        <Icon name="layers" size={16} />
        {MATERIAL_GROUP_LABELS[kind]}
      </span>
      <select
        ref={restoreFocus("choose")}
        aria-label="Choose material in group"
        value={index}
        onChange={(event) => show(Number(event.target.value), "choose")}
      >
        {refs.map((ref, i) => (
          <option key={i} value={i}>
            {ref.namespace}/{ref.name}
          </option>
        ))}
      </select>
      <div className="materials-group-pager">
        <IconButton
          ref={restoreFocus("previous")}
          size="sm"
          label="Previous material"
          icon={<Icon name="arrow-left" size={16} />}
          disabled={index === 0}
          onClick={() => show(index - 1, "previous")}
        />
        <span aria-live="polite" aria-atomic="true">
          {index + 1} of {refs.length}
          {partial ? " on page" : ""}
        </span>
        <IconButton
          ref={restoreFocus("next")}
          size="sm"
          label="Next material"
          icon={<Icon name="arrow-right" size={16} />}
          disabled={index === refs.length - 1}
          onClick={() => show(index + 1, "next")}
        />
      </div>
    </nav>
  );
}
