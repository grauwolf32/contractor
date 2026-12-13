import { Icon } from "../../app/icon";
import { loadedCount } from "../../widgets/portfolio/series";
import type { IssueFilters } from "./links";
import type { ratings } from "./ratings";
import "./ratings.css";

export function RatingPanel({
  group,
  filters,
  change,
  max,
}: {
  group: ReturnType<typeof ratings>;
  filters: IssueFilters;
  change: (filters: Partial<IssueFilters>) => void;
  max: number;
}) {
  const { state, title, human, rows, total } = group;
  return (
    <section className="pf-panel issues-ratings" aria-label={title}>
      <button
        type="button"
        className="issues-ratings-title"
        onClick={() => change({ state })}
        aria-pressed={filters.state === state && !filters.rating}
      >
        <span className={"pf-mark " + (human ? "green" : "amber")}>
          <Icon name={human ? "check" : "issues"} size={16} />
        </span>
        {title}
        <b>{total}</b>
        <Icon name="chevron-right" size={15} />
      </button>
      <p>
        {human
          ? "Current decisions · Analyst severity only"
          : "Awaiting review · Original suggestion"}
      </p>
      {rows.map(({ level, label, count }) => {
        const selected = filters.state === state && filters.rating === level;
        const outsideQueue = !human && level === "informational" && !count;
        return (
          <button
            key={level}
            type="button"
            data-rating={level}
            aria-pressed={selected}
            disabled={!count && !selected}
            onClick={() =>
              change({ state, rating: selected ? undefined : level })
            }
          >
            <span>{label}</span>{" "}
            {outsideQueue ? (
              <small>Outside review queue</small>
            ) : (
              <>
                <span aria-hidden="true">
                  <span style={{ width: (100 * count) / max + "%" }} />
                </span>
                <b>{loadedCount(count, group.partial)}</b>
              </>
            )}
          </button>
        );
      })}
    </section>
  );
}
