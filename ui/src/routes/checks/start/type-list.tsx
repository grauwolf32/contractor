import { useState } from "react";
import { Link, useNavigate } from "react-router";

import { ContextLink } from "../../../app/context-navigation";
import { ErrorNotice } from "../../../app/error-notice";
import { Icon } from "../../../app/icon";
import {
  Button,
  EmptyState,
  Kbd,
  ListPane,
  ListRow,
  ListSection,
  useListNavigation,
} from "../../../ui";
import {
  COMPACT_GROUP_SIZE,
  GROUP_TITLES,
  groupTypes,
  searchTypes,
} from "./type-groups";
import type { RowView, StartCheck } from "./use-start-check";

/** One continuation control, also available when the type list is folded. */
export function MaterialProgress({
  materials,
}: {
  materials: StartCheck["materials"];
}) {
  if (!materials.hasMore) return null;
  return (
    <div className="start-type-inventory ui-caption">
      <span role="status">{materials.items?.length ?? 0} materials loaded</span>
      <Button
        variant="link"
        size="xs"
        pending={materials.loadingMore}
        pendingLabel="Loading…"
        onClick={materials.loadMore}
        aria-label="Load more materials"
      >
        Load more
      </Button>
    </div>
  );
}

function TypeRow({ row }: { row: RowView }) {
  return (
    <ListRow
      to={row.href}
      selected={row.selected}
      title={row.presentation.label}
      clamp={false}
      trailing={
        row.suggested ? (
          <span className="start-badge">Suggested</span>
        ) : row.selected ? (
          <Icon name="chevron-right" size={15} />
        ) : undefined
      }
    />
  );
}

/** Rendering and keyboard navigation both use the same visible rows. */
export function TypeList({
  model,
  enabled,
}: {
  model: StartCheck;
  enabled: boolean;
}) {
  const { catalog, materials, project } = model;
  const { query } = catalog;
  const navigate = useNavigate();
  const [search, setSearch] = useState("");
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const term = search.trim();
  const rows = term ? searchTypes(model.rows, term) : model.rows;
  const count = rows.length;
  const sections = groupTypes(rows).map(({ state, groups, splitReady }) => ({
    state,
    splitReady,
    heading:
      state === "missing" && !materials.complete
        ? "No format match yet"
        : GROUP_TITLES[state],
    size: groups.reduce((sum, group) => sum + group.members.length, 0),
    groups: groups.map((group, index) => {
      const selected = group.members.some((row) => row.selected);
      // Large sections start folded so the next topics stay in reach.
      const leading =
        index === 0 || (index === 1 && groups[0]?.members.length === 1);
      const open =
        expanded[group.key] ??
        (term !== "" ||
          selected ||
          count <= 10 ||
          (leading && group.members.length <= COMPACT_GROUP_SIZE));
      return { ...group, open };
    }),
  }));
  const visible = sections.flatMap((section) =>
    section.groups.flatMap((group) => (group.open ? group.members : [])),
  );
  const { containerProps } = useListNavigation({
    enabled,
    count: model.listReady ? visible.length : 0,
    index: visible.findIndex((row) => row.selected),
    onMove: (index) => {
      const row = visible[index];
      if (row !== undefined) void navigate(row.href, { replace: true });
    },
  });
  // Changing the project keeps what the user typed and the chosen type.
  const changeProject = model.href({
    project: undefined,
    objective: model.repeat ? undefined : model.objective.trim() || undefined,
    repeat: undefined,
    namespace: undefined,
    material: undefined,
    revision: undefined,
  });

  let body;
  if (query.error !== null && query.data === undefined)
    body = (
      <div className="start-pane-block">
        <ErrorNotice
          error={query.error}
          context="Check types could not be loaded."
          onRetry={() => void query.refetch()}
          retryPending={query.isFetching}
        />
      </div>
    );
  else if (!model.listReady)
    body = (
      <p className="start-pane-block ui-caption" role="status">
        Checking which check types your materials support…
      </p>
    );
  else if (count === 0)
    body = (
      <EmptyState
        title={
          model.rows.length === 0
            ? "No check types are published"
            : "No matching check types"
        }
      >
        {model.rows.length === 0
          ? "An operator publishes check types on the server. None are listed yet."
          : "Try another name, material or result."}
      </EmptyState>
    );
  else
    body = (
      <div {...containerProps}>
        {sections.map(({ state, groups, splitReady, size, heading }) => (
          <section
            key={state}
            className="start-type-section"
            aria-label={heading}
          >
            {(splitReady ||
              (state === "missing" &&
                sections.some((section) => section.splitReady))) && (
              <h3 className="start-ready-heading">
                {splitReady && <Icon name="goal" size={16} />}
                {heading} <span className="start-group-count">{size}</span>
              </h3>
            )}
            {groups.map(({ key, topic, title, icon, members, open }) => (
              <div key={key} className="start-type-group" data-topic={topic}>
                <Button
                  variant="ghost"
                  size="sm"
                  className="start-group-toggle"
                  aria-expanded={open}
                  onClick={() =>
                    setExpanded((current) => ({ ...current, [key]: !open }))
                  }
                >
                  <Icon name={icon} size={16} />
                  <span>{title}</span>{" "}
                  <span className="start-group-count">{members.length}</span>
                  <Icon
                    name={open ? "chevron-down" : "chevron-right"}
                    size={14}
                  />
                </Button>
                {open && (
                  <ListSection aria-label={title}>
                    {members.map((row) => (
                      <TypeRow key={row.key} row={row} />
                    ))}
                  </ListSection>
                )}
              </div>
            ))}
          </section>
        ))}
      </div>
    );

  return (
    <ListPane
      title={
        <>
          Choose a check type{" "}
          {model.listReady && (
            <span className="start-type-count" aria-live="polite">
              {count}
            </span>
          )}
        </>
      }
      titleAs="h2"
      toolbar={
        <>
          <label className="start-type-search">
            <Icon name="search" size={16} />
            <input
              className="ui-control"
              type="search"
              aria-label="Find a check type"
              value={search}
              onChange={(event) => {
                setSearch(event.target.value);
                setExpanded({});
              }}
              onKeyDown={(event) => {
                if (
                  event.nativeEvent.isComposing ||
                  event.altKey ||
                  event.ctrlKey ||
                  event.metaKey ||
                  event.shiftKey
                )
                  return;
                if (event.key !== "ArrowDown" && event.key !== "Enter") return;
                const first = event.currentTarget
                  .closest(".ui-list-pane")
                  ?.querySelector<HTMLAnchorElement>("a.ui-row-control");
                if (!first) return;
                event.preventDefault();
                if (event.key === "Enter") first.click();
                else first.focus();
              }}
              placeholder="Search by name or result"
            />
          </label>
          {enabled && model.listReady && (
            <MaterialProgress materials={materials} />
          )}
        </>
      }
      actions={<Link to={changeProject}>Change project</Link>}
      footer={
        <>
          <span>
            <Kbd>J</Kbd> <Kbd>K</Kbd> move
          </span>
          <ContextLink to="/catalog/audit-presets" returnLabel="Start a check">
            See all check types
          </ContextLink>
        </>
      }
    >
      {model.unknownType === undefined ? null : (
        <p className="start-pane-block start-notice" role="status">
          {model.unknownType.partial ? (
            <>
              No check type named <code>{model.unknownType.name}</code> is among
              those loaded so far. Load more check types to look further.
            </>
          ) : (
            <>
              This server lists no check type named{" "}
              <code>{model.unknownType.name}</code>. Choose one below.
            </>
          )}
        </p>
      )}
      {project === undefined && model.listReady ? (
        <p className="start-pane-block start-notice" role="status">
          The project could not be loaded, so its live target is unknown.
        </p>
      ) : null}
      {model.listReady &&
      materials.items === undefined &&
      materials.error !== null ? (
        <div className="start-pane-block">
          <ErrorNotice
            error={materials.error}
            context="The project's materials could not be loaded, so readiness is unknown."
          />
          <Button
            size="sm"
            pending={materials.retrying}
            onClick={materials.retry}
          >
            Retry loading materials
          </Button>
        </div>
      ) : null}
      {/* A failed refresh or "Load more" keeps the check types read before. */}
      {query.error !== null && query.data !== undefined ? (
        <div className="start-pane-block">
          <ErrorNotice
            error={query.error}
            context={
              query.isFetchNextPageError
                ? "More check types could not be loaded."
                : "Check types could not be refreshed. The list shows the ones read before."
            }
            onRetry={() =>
              void (query.isFetchNextPageError
                ? query.fetchNextPage()
                : query.refetch())
            }
            retryPending={query.isFetching}
          />
        </div>
      ) : null}
      {body}
      {query.hasNextPage ? (
        <div className="start-pane-block">
          <Button
            size="sm"
            pending={query.isFetchingNextPage}
            pendingLabel="Loading…"
            onClick={() => void query.fetchNextPage()}
          >
            Load more check types
          </Button>
        </div>
      ) : null}
    </ListPane>
  );
}
