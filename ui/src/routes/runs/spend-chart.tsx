import { dateLabel } from "../../ui/analytics-helpers";
import { TERMINAL_RUN_STATES as states } from "../../api/runs";
import { ComparisonLine } from "../../ui/comparison-line";
import { useState, type CSSProperties } from "react";
import { formatUSD as usd } from "../../app/format";
import { Icon } from "../../app/icon";
import {
  type Analytics,
  average,
  capital,
  comparable,
  complete,
  delta,
  full,
  money,
  nf,
  pct,
  tone,
  units,
  width,
} from "./spend-format";

const colors = { succeeded: "s0", failed: "s1", cancelled: "s2" };
function tick(max: bigint) {
  // Four grid intervals. Keep headroom small for both cents and large totals.
  let magnitude = 10n ** 16n;
  while (magnitude * 400n < max) magnitude *= 10n;
  return (
    [1n, 2n, 5n, 10n, 15n, 20n, 25n, 50n, 100n]
      .map((n) => n * magnitude)
      .find((n) => 4n * n >= max) ?? magnitude * 100n
  );
}

type ChartProps = Analytics & { selectedDay?: string | undefined };
function Trend({ data, drill, selectedDay }: ChartProps) {
  const [compare, setCompare] = useState(true);
  const { daily, current, previous } = data;
  const days = daily.length;
  const canCompare = comparable(data) && previous.count > 0;
  const show = compare && canCompare;
  const step = tick(
    daily
      .flatMap((d) => [units(d.amount), canCompare ? units(d.previous) : 0n])
      .reduce((a, b) => (a > b ? a : b)),
  );
  const scale = 4n * step;
  return (
    <section className="panel trend">
      <div className="title">
        <h3>{complete(current) ? "Daily spend" : "Known daily spend"}</h3>
        {canCompare ? (
          <button
            className="comparison"
            aria-pressed={compare}
            onClick={() => setCompare(!compare)}
          >
            <i />
            Previous {days} days
          </button>
        ) : (
          <small>
            {comparable(data) ? "No prior runs" : "Incomplete pricing"}
          </small>
        )}
      </div>
      <div className="legend">
        {states.map((s) => (
          <button key={s} onClick={() => drill("state", s)}>
            <i className={"dot " + colors[s]} />
            {capital(s)}
          </button>
        ))}
      </div>
      {daily.some((d) => d.count > 0 && d.amount === null) && (
        <small className="spend-unpriced-key">
          <i />
          Unpriced ·{" "}
          {nf(
            daily.reduce(
              (sum, d) => sum + (d.amount === null ? d.count : 0),
              0,
            ),
          )}{" "}
          runs on days without prices
        </small>
      )}
      {days === 30 && (
        <label className="spend-date-select">
          View runs for
          <select
            value={selectedDay ?? ""}
            onChange={(e) => {
              if (e.target.value) drill("day", e.target.value);
              else drill();
            }}
          >
            <option value="">All dates</option>
            {daily.map((d) => (
              <option key={d.day} value={d.day}>
                {dateLabel(d.day)} · {nf(d.count)} runs ·{" "}
                {!d.count
                  ? "No runs"
                  : d.amount === null
                    ? "Unpriced"
                    : usd(d.amount)}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className={"plot" + (days === 30 ? " many" : "")}>
        {[0, 1, 2, 3, 4].map((i) => (
          <div key={i} className="gridline" style={{ bottom: i * 25 + "%" }}>
            <span>{money(BigInt(i) * step).replace(/\.00$/, "")}</span>
          </div>
        ))}
        {show && (
          <ComparisonLine
            className="line"
            percentages={daily.map((d) => width(units(d.previous), scale))}
          />
        )}
        {daily.map((d, i) => {
          const label = dateLabel(d.day);
          const total = units(d.amount);
          const title = !d.count
            ? "No runs"
            : d.amount === null
              ? "Unpriced"
              : usd(d.amount);
          const visible =
            days === 7 || i === days - 1 || (i % 5 === 0 && i !== 25);
          return (
            <button
              key={d.day}
              className="col"
              aria-pressed={selectedDay === d.day}
              data-today={d.day === data.asOf?.slice(0, 10) || undefined}
              aria-label={label + " · " + title + " · " + nf(d.count) + " runs"}
              onClick={() => drill("day", d.day)}
            >
              {d.count > 0 && total === 0n && (
                <i
                  className={
                    d.amount === null ? "spend-no-price" : "spend-zero"
                  }
                />
              )}
              <span
                className="stack"
                style={{ height: width(total, scale) + "%" }}
              >
                {states.map((s) =>
                  units(d[s]) > 0n ? (
                    <i
                      key={s}
                      className={colors[s]}
                      style={{
                        flex: Math.max(0.0001, width(units(d[s]), total)),
                      }}
                    />
                  ) : null,
                )}
              </span>
              {show && (
                <i
                  className="point"
                  style={{ bottom: width(units(d.previous), scale) + "%" }}
                />
              )}
              <span className="daylabel">{visible ? label : ""}</span>
              <span
                className="hovercard"
                style={
                  { "--off": (-100 * i) / (days - 1) + "%" } as CSSProperties
                }
              >
                <b>
                  {label} · {nf(d.count)} runs
                </b>
                {d.amount === null && d.count > 0 && (
                  <span className="caution">Unpriced</span>
                )}
                {states.map((s) => (
                  <span key={s}>
                    <i className={"dot " + colors[s]} />
                    {capital(s)}
                    <b>{usd(d[s])}</b>
                  </span>
                ))}
                <span>
                  {complete(current) ? "Total" : "Known"}
                  <b>{usd(d.amount)}</b>
                </span>
                {show && (
                  <span>
                    {dateLabel(d.day, -days)}
                    <b>{usd(d.previous)}</b>
                  </span>
                )}
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}

function Driver({ data, drill }: Analytics) {
  const row = data.driver;
  if (!row) return null;
  const { current: t, previous: p } = row;
  const valid = comparable(data);
  const diff = units(t.amount) - units(p.amount);
  const net = units(data.current.amount) - units(data.previous.amount);
  const max = valid && diff < 0n ? units(p.amount) : units(t.amount);
  const bar = (label: string, v: string | null, prior = false) => (
    <div className="barline">
      <small>{label}</small>
      <div className="track">
        <div
          style={{ width: width(units(v), max) + "%" }}
          className={prior ? "prev" : ""}
        />
      </div>
      <b>{usd(v)}</b>
    </div>
  );
  const fact = (label: string, prev: string, now: string) => (
    <div>
      <small>{label}</small>
      <strong>
        {prev}
        <Icon name="arrow-right" size={14} />
        {now}
      </strong>
    </div>
  );
  return (
    <section className="panel driver">
      <div className="title">
        <h3>
          <Icon name="trend" size={18} />
          {valid && diff > 0n ? "Largest increase" : "Highest spend"}
        </h3>
        {valid ? (
          <span className={"delta " + tone(diff)}>{delta(diff)}</span>
        ) : (
          <small>Known cost</small>
        )}
      </div>
      <b className="focusname">{row.name}</b>
      {bar("This period", t.amount)}
      {valid ? (
        <>
          {bar("Previous", p.amount, true)}
          <div className="driverstats">
            {fact("Runs", nf(p.count), nf(t.count))}
            {fact("Avg. per run", money(average(p)), money(average(t)))}
          </div>
          <div className="net">
            <span>Overall change</span>
            <strong className={tone(net)}>{delta(net)}</strong>
          </div>
        </>
      ) : (
        <p>
          {nf(full(t))} of {nf(t.count)} runs have complete pricing. A
          comparison needs complete prices in both periods.
        </p>
      )}
      <footer>
        <span>
          {valid ? (
            <>
              Other workflows{" "}
              <b className={tone(net - diff)}>{delta(net - diff)}</b>
            </>
          ) : (
            pct(units(t.amount), units(data.current.amount)) + " of known spend"
          )}
        </span>
        <button className="go" onClick={() => drill("workflow", row.key)}>
          View {nf(t.count)} {t.count === 1 ? "run" : "runs"}{" "}
          <Icon name="arrow-right" size={15} />
        </button>
      </footer>
    </section>
  );
}

export function SpendCharts(props: ChartProps) {
  return (
    <div className="charts">
      <Trend {...props} />
      <Driver {...props} />
    </div>
  );
}
