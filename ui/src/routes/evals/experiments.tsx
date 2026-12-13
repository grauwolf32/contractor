import { rates, filterExperiments } from "./experiment-filters";
import { Link, type To } from "react-router";
import { Icon } from "../../app/icon";
import { RecordedTime } from "../../app/recorded-time";
import { StatusChip } from "../../ui";
import {
  evalConclusionLabel,
  evalFreshnessText,
  evalStateLabel,
  experimentPath,
} from "./labels";
import { finished, type ExperimentRow } from "./comparison-group";
import { rate } from "./efficiency-data";
import { VariantMark } from "./ranking-plot";

const outcomes = [
  "All outcomes",
  "Finished",
  "More passes",
  "Fewer passes",
  "In progress",
] as const;
export function Highlights({
  items,
  outcome,
  pick,
}: {
  items: ExperimentRow[];
  outcome: string;
  pick: (s: string) => void;
}) {
  const selectors = new Set(
    items
      .filter(finished)
      .flatMap((x) => (x.variants ?? []).map((v) => v.selector)),
  );
  return (
    <div className="eh-kpis" aria-label="On this page">
      {(["Finished", "More passes", "Fewer passes"] as const).map(
        (label, i) => {
          const group = filterExperiments(items, "", label);
          return (
            <button
              key={label}
              type="button"
              aria-pressed={outcome === label}
              onClick={() => pick(outcome === label ? "" : label)}
            >
              <span>
                <span className="eh-mark" data-tone={[2, 4, 3][i]}>
                  <Icon
                    name={i === 0 ? "goal" : i === 1 ? "trend" : "workflow"}
                    size={14}
                  />
                </span>
                {label}
              </span>
              <b>{group.length}</b>
              <small>
                {i === 0
                  ? group
                      .reduce(
                        (n, x) =>
                          n +
                          (finished(x)
                            ? (x.summary?.completeQualityPairs ?? 0)
                            : 0),
                        0,
                      )
                      .toLocaleString("en-US") + " graded pairs"
                  : i === 1
                    ? "Candidate ahead"
                    : "Review trade-offs"}
              </small>
            </button>
          );
        },
      )}
      <Link to="/evals/leaderboard">
        <span>
          <span className="eh-mark" data-tone="1">
            <Icon name="layers" size={14} />
          </span>
          Versions compared
        </span>
        <b>{selectors.size}</b>
        <small>Open leaderboard →</small>
      </Link>
    </div>
  );
}
export function OutcomePicker({
  value,
  pick,
}: {
  value: string;
  pick: (s: string) => void;
}) {
  return (
    <label className="eh-select">
      <Icon name="filter" size={14} />
      <select
        aria-label="Experiment outcome"
        value={value}
        onChange={(ev) => pick(ev.target.value)}
      >
        {outcomes.map((o, i) => (
          <option key={o} value={i ? o : ""}>
            {o}
          </option>
        ))}
      </select>
    </label>
  );
}
export function ExperimentTable({
  items,
  selection,
}: {
  items: ExperimentRow[];
  selection: (id: string) => To;
}) {
  return (
    <>
      <div className="eh-ex-row eh-columns">
        <span>Experiment</span>
        <span>Baseline → Candidate</span>
        <span>Pass rate</span>
        <span>Conclusion</span>
      </div>
      <ul
        aria-keyshortcuts="J K ArrowDown ArrowUp Enter"
        className="eh-ex-list"
      >
        {items.map((item, i) => {
          const stats = rates(item),
            state = evalStateLabel(item.state),
            conclusion =
              item.summary && evalConclusionLabel(item.summary.conclusion);
          const [a, b] = item.variants ?? [];
          return (
            <li className="eh-ex-row" key={item.experimentId}>
              <div className="eh-identity">
                <VariantMark index={i + 1} />
                <div>
                  <Link to={selection(item.experimentId)}>{item.name}</Link>
                  <small>
                    {item.datasetId && item.datasetId + " · "}
                    <strong>{state.label}</strong> ·{" "}
                    <RecordedTime value={item.updatedAt} />
                  </small>
                </div>
              </div>
              <span>
                {a && b ? (
                  <>
                    {a.selector} → <b>{b.selector}</b>
                  </>
                ) : (
                  "—"
                )}
              </span>
              <span>
                {stats ? (
                  <>
                    <b>{rate(stats.pass)}%</b>{" "}
                    <b data-better={stats.diff === 0 ? "same" : stats.diff > 0}>
                      {stats.diff > 0 ? "+" : ""}
                      {rate(stats.diff)} pp
                    </b>
                  </>
                ) : (
                  "—"
                )}
              </span>
              <span>
                {conclusion ? (
                  <StatusChip tone={conclusion.tone} size="sm">
                    {conclusion.label}
                  </StatusChip>
                ) : (
                  "Pending"
                )}
                {item.freshness && item.freshness !== "current" && (
                  <small data-stale={item.freshness === "stale" || undefined}>
                    {evalFreshnessText(item.freshness)}
                  </small>
                )}
              </span>
              {item.state !== "draft" && (
                <Link
                  className="eh-btn"
                  to={experimentPath(item.experimentId, "efficiency")}
                >
                  <Icon name="trend" size={14} />
                  Efficiency
                </Link>
              )}
            </li>
          );
        })}
      </ul>
      {!items.length && <p className="eh-empty">No matches on this page.</p>}
    </>
  );
}
