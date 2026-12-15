import { Link, useSearchParams } from "react-router";
import { Icon } from "../../app/icon";
import { duration } from "../../ui/analytics-helpers";
import {
  display,
  rate,
  value,
  priced,
  type Totals,
  type Measure,
} from "./efficiency-data";
import { measure, rank, type Ranked } from "./ranking";
import { PromptCacheLine } from "../../widgets/llm-cost/prompt-cache";
import { RankingPlot, VariantMark } from "./ranking-plot";

const metrics = {
  pass: "Pass rate",
  cost: "Cost / pass",
  time: "Median time",
  spend: "LLM spend",
} as const;
const order = Object.keys(metrics) as Measure[];
function delta(t: Totals, k: Measure) {
  const a = value(t, k, "a"),
    b = value(t, k, "b");
  if (a === null || b === null || (k === "cost" && a === 0n))
    return <span>—</span>;
  const sign = b === a ? "" : b > a ? "+" : "−";
  const magnitude = Math.abs(Number(b - a));
  return (
    <b data-better={a === b ? "same" : k === "pass" ? b > a : b < a}>
      {sign}
      {k === "pass"
        ? rate(magnitude / 10000) + " pp"
        : k === "time"
          ? duration(magnitude / 1000)
          : rate((magnitude * 100) / Number(a)) + "%"}
    </b>
  );
}

function Focus({ row }: { row: Ranked }) {
  const { pair: p, arm } = row,
    t = p.total;
  const base = arm === "a";
  const url =
    "/evals/efficiency?" +
    new URLSearchParams({
      experiment: p.id,
      viewSnapshot: p.snapshot,
    }).toString();
  return (
    <section className="eh-panel eh-focus" aria-label="Selected variant">
      <div className="eh-row">
        <VariantMark index={row.color} />
        <div className="eh-name">
          <h2>{p[arm]}</h2>
          <small>
            {base ? "Baseline · " + t.a.variantId : "Compared with " + p.a}
          </small>
        </div>
        <span className="eh-badge">
          <Icon name="check" size={12} />
          Selected
        </span>
      </div>
      <div className="eh-metrics">
        {(["pass", "cost", "time"] as const).map((k) => (
          <div key={k}>
            <span>{k === "cost" ? "Cost per pass" : metrics[k]}</span>
            <strong>{display(t, k, arm)}</strong>
            {base ? <small>A</small> : delta(t, k)}
          </div>
        ))}
      </div>
      <p>
        {t[arm].passed} of {t.count} passed · {t.timed} timed · {t.priced}{" "}
        priced
        {t.estimated ? (t.reported ? " · mixed prices" : " · estimated") : ""}
      </p>
      <div className="eh-tools">
        <Link className="eh-badge" to={url + "&filter=gain"}>
          <Icon name="trend" size={13} />B · {t.gain}{" "}
          {t.gain === 1 ? "gain" : "gains"}
        </Link>
        <Link className="eh-badge warn" to={url + "&filter=lost"}>
          <Icon name="workflow" size={13} />
          {t.lost} {t.lost === 1 ? "regression" : "regressions"}
        </Link>
      </div>
      <footer className="eh-row">
        <Link to={url}>View paired results →</Link>
        <small>{p.name}</small>
      </footer>
    </section>
  );
}

export function Rankings({
  rows,
  dataset,
}: {
  rows: Ranked[];
  dataset: string;
}) {
  const [p, set] = useSearchParams();
  const sort = order.find((k) => k === p.get("sort")) ?? "pass";
  const axis = p.get("axis") === "time" ? "time" : "cost";
  const min =
    [0, 50, 75, 80, 90, 95, 100].find((n) => String(n) === p.get("min")) ?? 0;
  function change(key: string, val: string) {
    const next = new URLSearchParams(p);
    next.set(key, val);
    set(next, { preventScrollReset: true });
  }
  const visible = rank(rows, sort, min);
  const select = (r: Ranked) => change("variant", r.key);
  const selected =
    visible.find((r) => r.key === p.get("variant")) ??
    visible.find((r) => r === rows[1]) ??
    visible[0];
  const incomplete = rows.some((r) => !priced(r.pair.total));
  const places = new Map<bigint, number>();
  let ranked = 0;
  for (const row of visible) {
    const score = measure(row, sort);
    if (score === null) continue;
    ranked++;
    if (!places.has(score)) places.set(score, ranked);
  }
  return (
    <>
      {selected && (
        <div className="eh-duo">
          <RankingPlot
            rows={visible}
            selected={selected}
            select={select}
            axis={axis}
            onAxis={(a) => change("axis", a)}
          />
          <Focus row={selected} />
        </div>
      )}
      <section className="eh-panel eh-board" aria-label="Rankings">
        <header className="eh-row">
          <div className="eh-tools">
            <h2>Rankings</h2>
            <small className="eh-count">{ranked}</small>
            <small>
              {rows[0]?.pair.total.count} pairs · {dataset}
            </small>
          </div>
          <div className="eh-tools">
            <label className="eh-select">
              <Icon name="filter" size={14} />
              <select
                aria-label="Minimum pass rate"
                value={min}
                onChange={(ev) => change("min", ev.target.value)}
              >
                {[0, 50, 75, 80, 90, 95, 100].map((n) => (
                  <option key={n} value={n}>
                    {n ? n + "% or higher" : "Any pass rate"}
                  </option>
                ))}
              </select>
            </label>
            <label className="eh-select">
              <Icon name="sort" size={14} />
              <select
                aria-label="Rank by"
                value={sort}
                onChange={(ev) => change("sort", ev.target.value)}
              >
                {order.map((k) => (
                  <option key={k} value={k}>
                    {metrics[k]}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </header>
        <div className="eh-grid eh-columns">
          <span>#</span>
          <span>Variant</span>
          {order.map((k) => (
            <button
              type="button"
              aria-pressed={k === sort}
              key={k}
              onClick={() => change("sort", k)}
            >
              {metrics[k]} {sort === k ? (k === "pass" ? "↓" : "↑") : "↕"}
            </button>
          ))}
          <span>Passed</span>
        </div>
        {visible.map((row) => {
          const { pair, arm } = row,
            t = pair.total;
          const n = measure(row, sort);
          const place = n === null ? "—" : places.get(n);
          return (
            <button
              type="button"
              className="eh-grid eh-item"
              data-tone={row.color % 6}
              aria-pressed={row === selected}
              key={row.key}
              onClick={() => select(row)}
            >
              <span>{place}</span>
              <span className="eh-identity">
                <VariantMark index={row.color} />
                <span>
                  <b title={t[arm].variantId}>{pair[arm]}</b>
                  <small>
                    #{Math.floor(row.color / 2) + 1} ·{" "}
                    {arm === "a" ? "A · Baseline" : "B · Candidate"} ·{" "}
                    {pair.name}
                  </small>
                </span>
              </span>
              <span className="eh-progress">
                <i>
                  <i style={{ width: (100 * t[arm].passed) / t.count + "%" }} />
                </i>
                <b>{display(t, "pass", arm)}</b>
              </span>
              {(["cost", "time", "spend"] as const).map((k) => (
                <span key={k}>
                  <small>{metrics[k]}</small>
                  {k === "spend" && !priced(t) && t[arm].amount !== null
                    ? "≥ "
                    : ""}
                  {display(t, k, arm)}
                  {k === "spend" && (
                    <PromptCacheLine value={t[arm].promptCache} />
                  )}
                </span>
              ))}
              <span>
                {t[arm].passed} / {t.count}{" "}
                <Icon name="chevron-right" size={13} />
              </span>
            </button>
          );
        })}
        {!visible.length && (
          <div className="eh-empty">
            No variants meet this threshold.{" "}
            <button className="eh-btn" onClick={() => change("min", "0")}>
              Clear threshold
            </button>
          </div>
        )}
        <footer className="eh-row">
          <small>
            {rows.length / 2} {rows.length === 2 ? "experiment" : "experiments"}{" "}
            · A baseline, B candidate
            {incomplete
              ? " · Partial prices excluded from cost and spend ranks"
              : ""}
          </small>
          <Link to="/evals">View experiments →</Link>
        </footer>
      </section>
    </>
  );
}
