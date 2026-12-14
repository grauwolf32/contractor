import { useRef, useState } from "react";
import type { EvalSeries } from "../../api/evals";
import {
  compactId,
  formatShortDateTime,
  formatTimestamp,
} from "../../app/format";
import { Icon } from "../../app/icon";
import { datasetLabel } from "./comparison-group";

function size(count: number) {
  return count + " " + (count === 1 ? "experiment" : "experiments");
}

export function SeriesPicker({
  groups,
  active,
  count,
  onChoose,
}: {
  groups: EvalSeries[];
  active: EvalSeries | undefined;
  count: number;
  onChoose: (experiment: string) => void;
}) {
  const [search, setSearch] = useState("");
  const [open, setOpen] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  const field = useRef<HTMLInputElement>(null);
  const term = search.trim().toLowerCase();
  const matches = groups.filter((g) =>
    [
      g.name,
      g.projectId,
      g.dataset?.id,
      g.dataset?.revision,
      g.seriesId,
      g.experimentId,
    ].some((v) => v?.toLowerCase().includes(term)),
  );
  function close() {
    setSearch("");
    setOpen(false);
    toggle.current?.focus();
  }
  return (
    <section
      className="eh-panel eh-series"
      aria-label="Comparison series"
      onKeyDown={(ev) => {
        if (open && ev.key === "Escape") {
          ev.preventDefault();
          close();
        }
      }}
    >
      <button
        className="eh-series-toggle"
        ref={toggle}
        type="button"
        aria-expanded={open}
        onClick={() => {
          if (open) {
            close();
            return;
          }
          setOpen(true);
          requestAnimationFrame(() => field.current?.focus());
        }}
      >
        <span className="eh-mark" data-tone="1">
          <Icon name="dataset" size={17} />
        </span>
        <span className="eh-series-name">
          <small>Comparison series</small>
          <strong title={active?.dataset?.revision}>
            {active?.dataset
              ? datasetLabel(active.dataset)
              : (active?.name ?? "Choose a series")}
          </strong>
        </span>
        {active && (
          <>
            <span className="eh-badge">{size(count)}</span>
            {active.dataset && (
              <span className="eh-series-anchor" title={active.name}>
                Latest · {active.name}
              </span>
            )}
          </>
        )}
        <span className="eh-series-action">
          {open ? "Close" : "Change series"}
          {!open && <span className="eh-count">{groups.length}</span>}
          <Icon name={open ? "chevron-up" : "chevron-down"} size={14} />
        </span>
      </button>
      {open && (
        <div className="eh-series-list">
          <div className="eh-row">
            <label className="eh-search">
              <Icon name="search" size={15} />
              <input
                ref={field}
                type="search"
                aria-label="Search series"
                placeholder="Search series…"
                title="Dataset, revision, latest experiment or workspace ID"
                value={search}
                onChange={(ev) => setSearch(ev.target.value)}
              />
            </label>
            <small>
              {matches.length} of {groups.length} series
            </small>
          </div>
          <div className="eh-series-options">
            {matches.map((g) => (
              <button
                type="button"
                key={g.seriesId}
                aria-pressed={active?.seriesId === g.seriesId}
                onClick={() => {
                  if (active?.seriesId !== g.seriesId) onChoose(g.experimentId);
                  close();
                }}
              >
                <span className="eh-series-name">
                  <strong title={g.dataset?.revision}>
                    {g.dataset ? datasetLabel(g.dataset) : g.name}
                  </strong>
                  <small title={g.projectId}>
                    {g.dataset ? g.name : "Single experiment"} ·{" "}
                    {compactId(g.projectId)}
                  </small>
                </span>
                <span>{size(g.experimentCount)}</span>
                <small title={formatTimestamp(g.updatedAt)}>
                  {formatShortDateTime(g.updatedAt)}
                </small>
              </button>
            ))}
            {!matches.length && <p role="status">No matching series.</p>}
          </div>
        </div>
      )}
    </section>
  );
}
