import "./project-search.css";
import { useId, useState } from "react";

import type { Project } from "../../api/projects";
import { Icon } from "../../app/icon";
import { Button } from "../../ui";

const PAGE_SIZE = 50;

/** Search the supplied inventory without losing the page the user was browsing. */
export function useProjectSearch(
  label: string,
  pageLabel: string,
  initial?: { filter: string; page: number },
) {
  const filterId = useId();
  const [filter, setFilter] = useState(initial?.filter ?? "");
  const [page, setPage] = useState(initial?.page ?? 0);
  const needle = filter.trim().toLowerCase();
  const searching = needle !== "";
  const field = (
    <div className="projects-filter">
      <label className="ui-visually-hidden" htmlFor={filterId}>
        {label}
      </label>
      <Icon name="search" />
      <input
        id={filterId}
        type="search"
        placeholder={label}
        autoComplete="off"
        value={filter}
        onChange={(event) => {
          setFilter(event.target.value);
          setPage(0);
        }}
      />
    </div>
  );

  function results(items: readonly Project[]) {
    const matches = searching
      ? items.filter(
          (project) =>
            project.name.toLowerCase().includes(needle) ||
            project.description.toLowerCase().includes(needle) ||
            project.projectId.toLowerCase().includes(needle),
        )
      : items;
    const pages = Math.ceil(matches.length / PAGE_SIZE);
    const current = Math.max(0, Math.min(page, pages - 1));
    const visible = searching
      ? matches.slice(current * PAGE_SIZE, (current + 1) * PAGE_SIZE)
      : matches;
    const pagination =
      pages <= 1 ? null : (
        <nav className="pagination" aria-label={pageLabel}>
          <Button disabled={current === 0} onClick={() => setPage(current - 1)}>
            Previous
          </Button>
          <span className="ui-caption">
            Page {current + 1} of {pages}
          </span>
          <Button
            disabled={current + 1 >= pages}
            onClick={() => setPage(current + 1)}
          >
            Next
          </Button>
        </nav>
      );
    return { visible, count: matches.length, pagination };
  }
  return { filter, page, searching, field, results };
}
