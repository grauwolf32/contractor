import type { Efficiency } from "../../api/evals";
import { Icon } from "../../app/icon";
import {
  type Select,
  outcomes,
  priceDirection,
  barScale,
  display,
  keys,
  measures,
  priced,
  usable,
  type Measure,
} from "./efficiency-data";
import { Change } from "./efficiency-metrics";

const dots = {
  both: "dot both",
  miss: "dot miss",
  lost: "dot lost",
  gain: "dot gain",
  unresolved: "dot unresolved",
};
type Props = { data: Efficiency; select: Select };
export function Suites({
  data,
  metric,
  setMetric,
  select,
}: { metric: Measure; setMetric: (k: Measure) => void } & Props) {
  const t = data.total;
  const scale = barScale(data.suites, metric);
  return (
    <section className="panel trend suite-chart" tabIndex={-1}>
      <div className="title">
        <h3>By suite</h3>
        <div
          className="tabs ui-filter-chips"
          role="group"
          aria-label="Compare metric"
        >
          {keys.map((k) => (
            <button
              key={k}
              aria-pressed={metric === k}
              onClick={() => setMetric(k)}
            >
              {measures[k]}
            </button>
          ))}
        </div>
      </div>
      <div className="legend">
        <span>
          <i className="dot variant-a" />A · {t.a.variantId}
        </span>
        <span>
          <i className="dot variant-b" />B · {t.b.variantId}
        </span>
        <small>
          {metric === "time"
            ? "Median"
            : metric === "pass"
              ? "B − A"
              : "B vs A"}
        </small>
      </div>
      {!usable(t, metric) ? (
        <div className="inset-empty">
          <Icon name="coins" size={22} />
          <b>
            {priced(t) ? "Outcomes are incomplete" : "Pricing is incomplete"}
          </b>
          <span>
            {priced(t)
              ? t.unresolved + " pairs have unresolved outcomes."
              : t.count -
                t.priced +
                " pairs have missing or incomplete prices."}
          </span>
          <button
            className="go"
            onClick={() => select(priced(t) ? "unresolved" : "gaps")}
          >
            Inspect missing data <Icon name="arrow-right" size={14} />
          </button>
        </div>
      ) : (
        <div className="suite-list">
          {data.suites.map((s) => (
            <button
              key={s.suiteId}
              className="suite-bar"
              onClick={() => select("all", s.suiteId)}
            >
              <span className="suite-label">
                <b>{s.suiteId}</b>
                <small>{metric === "time" ? s.timed : s.count} pairs</small>
              </span>
              <span className="paired">
                {(["a", "b"] as const).map((arm) => (
                  <span key={arm} className="paired-bar">
                    <span className="track">
                      <i
                        className={"variant-" + arm}
                        style={{ width: scale(s, arm) }}
                      />
                    </span>
                    <b>
                      <span className="ui-visually-hidden">
                        {arm.toUpperCase()}{" "}
                      </span>
                      {display(s, metric, arm)}
                    </b>
                  </span>
                ))}
              </span>
              <span className="suite-change">
                <Change t={s} k={metric} />
              </span>
              <Icon name="chevron-right" size={14} />
            </button>
          ))}
        </div>
      )}
      {data.moreSuites && (
        <small>Showing 100 suites. Totals include all pairs.</small>
      )}
    </section>
  );
}

export function Outcomes({
  data,
  select,
  open,
}: { open: (id: string) => void } & Props) {
  const t = data.total,
    net = t.b.passed - t.a.passed;
  const focus = [...data.suites].sort((a, b) => b.lost - a.lost)[0];
  const action = t.lost
    ? "lost"
    : t.unresolved
      ? "unresolved"
      : t.gain
        ? "gain"
        : "all";
  const cheaper = usable(t, "cost") && t.a.passed > 0 && t.b.passed > 0;
  const cost = cheaper ? priceDirection(t) : null;
  return (
    <section className="panel driver trade">
      <div className="title">
        <h3>
          <Icon name="workflow" size={17} />
          Outcome changes
        </h3>
        <span className={"delta " + (net > 0 ? "down" : net < 0 ? "up" : "")}>
          {net > 0 ? "+" : ""}
          {net} net
        </span>
      </div>
      <b className="focusname">
        {t.unresolved
          ? t.unresolved + " unresolved pairs"
          : !priced(t)
            ? "Incomplete cost data"
            : cost === null
              ? "End-to-end results"
              : (cost < 0
                  ? "Lower cost"
                  : cost === 0n
                    ? "Same cost"
                    : "Higher cost") +
                (net > 0
                  ? ", more passes"
                  : net < 0
                    ? ", fewer passes"
                    : ", same pass rate")}
      </b>
      <p>
        B passed {t.b.passed} of {t.count} cases vs {t.a.passed} for A.{" "}
        {focus && t.lost > 1 && focus.lost > t.lost / 2
          ? `${focus.lost} of ${t.lost} regressions are in ${focus.suiteId}.`
          : ""}
      </p>
      {data.items.length > 0 && (
        <>
          <div
            className="outcome-grid"
            role="group"
            aria-label="Outcomes on this page"
          >
            {data.items.map((row, i) => {
              const text = `${row.suiteId} · ${row.caseId} · sample ${row.sample} · ${outcomes[row.outcome]}`;
              return (
                <button
                  key={row.pairId}
                  title={text}
                  aria-label={text}
                  className={row.outcome}
                  onClick={() => open(row.pairId)}
                  tabIndex={i === 0 ? 0 : -1}
                  onKeyDown={(e) => {
                    const step = new Map([
                      ["ArrowUp", -20],
                      ["ArrowDown", 20],
                      ["ArrowLeft", -1],
                      ["ArrowRight", 1],
                    ]).get(e.key);
                    if (!step) return;
                    e.preventDefault();
                    const cells =
                      e.currentTarget.parentElement?.querySelectorAll("button");
                    cells?.[i + step]?.focus();
                  }}
                />
              );
            })}
          </div>
          {data.items.length !== t.count && (
            <small>
              Grid shows {data.items.length}{" "}
              {data.items.length === 1 ? "pair" : "pairs"} on this page
            </small>
          )}
        </>
      )}
      <div className="outcomes">
        {(Object.keys(outcomes) as (keyof typeof outcomes)[])
          .filter((k) => k !== "unresolved" || t.unresolved)
          .map((k) => (
            <button key={k} onClick={() => select(k)}>
              <i className={dots[k]} />
              <b>{t[k]}</b>
              {outcomes[k]}
              {(k === "lost" || k === "gain") && t[k] !== 1 ? "s" : ""}
            </button>
          ))}
      </div>
      <footer>
        <span>{t.count} matched pairs</span>
        <button className="go" onClick={() => select(action)}>
          {action === "lost"
            ? `Review ${t.lost} regression${t.lost === 1 ? "" : "s"}`
            : action === "gain"
              ? "View gains"
              : action === "unresolved"
                ? "Review unresolved"
                : "View cases"}
          <Icon name="arrow-right" size={14} />
        </button>
      </footer>
    </section>
  );
}
