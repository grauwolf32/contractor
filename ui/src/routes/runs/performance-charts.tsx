import { duration } from "../../ui/analytics-helpers";
import { useState, type CSSProperties } from "react";
import type {
  Performance,
  PerformanceFilters,
} from "../../api/run-performance";
import { Icon } from "../../app/icon";
import { ComparisonLine } from "../../ui/comparison-line";
import { Coverage, Metric, Difference } from "../../ui/analytics";
import { nf, dateLabel } from "./spend-format";

export type TimingDrill = (
  facet: PerformanceFilters["facet"] | undefined,
  value: string,
  order?: PerformanceFilters["order"],
) => void;
type Props = { data: Performance; drill: TimingDrill };
type Stats = Performance["current"];

export function TimingSummary({ data, drill }: Props) {
  const { current: a, previous: b, daily } = data;
  const days = daily.length;
  const start = daily[0]!.day;
  const missing = a.count - a.timed;
  const card = (
    k: "elapsedMs" | "beforeMs" | "afterMs" | "p90Ms",
    name: string,
    icon: "clock" | "hourglass" | "play" | "trend",
    color: string,
  ) => (
    <Metric
      name={name}
      icon={icon}
      color={color}
      value={duration(a[k])}
      onClick={() =>
        k === "p90Ms" && a.timed
          ? drill("timing", "p90")
          : drill(
              undefined,
              "",
              k === "beforeMs"
                ? "before"
                : k === "afterMs"
                  ? "after"
                  : "elapsed",
            )
      }
    >
      {a.timed && b.timed ? (
        <>
          <Difference current={a[k]} previous={b[k]} /> vs prior {days}d
        </>
      ) : (
        "No comparison"
      )}
    </Metric>
  );
  return (
    <>
      <div className="summary">
        {card("elapsedMs", "Avg. elapsed", "clock", "money")}
        {card("beforeMs", "Before start", "hourglass", "teal")}
        {card("afterMs", "After start", "play", "runs")}
        {card("p90Ms", "P90 elapsed", "trend", "gold")}
      </div>
      <Coverage
        title={`${nf(a.timed)} of ${nf(a.count)} runs timed · ${dateLabel(start)} – ${dateLabel(start, days - 1)} UTC`}
        extra={`vs ${dateLabel(start, -days)} – ${dateLabel(start, -1)}`}
        warn={missing > 0 || b.timed < b.count}
      >
        <b>How time is measured</b>
        <p>
          All terminal outcomes by UTC finish day. Prior period: {nf(b.timed)}{" "}
          of {nf(b.count)} timed. Averages and P90 use runs with three ordered
          timestamps. Before start includes preparation. After start includes
          waits and retries.
        </p>
        <p>
          P90 is the duration reached by at least 90% of timed runs. Change
          compares average elapsed time. The slowdown card requires three timed
          runs in each period.
        </p>
        {missing > 0 && (
          <div className="quick">
            <button onClick={() => drill("timing", "missing")}>
              View {nf(missing)} excluded runs{" "}
              <Icon name="arrow-right" size={14} />
            </button>
          </div>
        )}
      </Coverage>
    </>
  );
}

export function SplitBar({ value, max }: { value: Stats; max: number }) {
  return (
    <span
      className="track timebar"
      title={`Before start ${duration(value.beforeMs)} · After start ${duration(value.afterMs)}`}
    >
      <i
        className="before"
        style={{ width: (100 * (value.beforeMs ?? 0)) / (max || 1) + "%" }}
      />
      <i
        className="after"
        style={{ width: (100 * (value.afterMs ?? 0)) / (max || 1) + "%" }}
      />
    </span>
  );
}

function Driver({ data, drill }: Props) {
  const row = data.driver;
  const a = row?.current ?? data.current;
  const b = row?.previous ?? data.previous;
  if (!a.timed)
    return (
      <section className="panel driver">
        <h3>
          <Icon name="clock" /> Missing timings
        </h3>
        <p>
          There are no complete timings for this period. Check the recorded
          timestamps for the affected runs.
        </p>
        <footer>
          <button className="go" onClick={() => drill("timing", "missing")}>
            View excluded runs <Icon name="arrow-right" size={14} />
          </button>
        </footer>
      </section>
    );
  const share = a.elapsedMs
    ? Math.round((100 * (a.beforeMs ?? 0)) / a.elapsedMs)
    : 0;
  const split =
    share >= 50 ? share + "% before start" : 100 - share + "% after start";
  const max = Math.max(a.elapsedMs ?? 0, b.elapsedMs ?? 0);
  const pre = (a.beforeMs ?? 0) - (b.beforeMs ?? 0);
  const post = (a.afterMs ?? 0) - (b.afterMs ?? 0);
  return (
    <section className="panel driver">
      <div className="title">
        <h3>
          <Icon name="trend" size={17} />
          {row ? "Largest slowdown" : "Time split"}
        </h3>
        <span
          className={
            "delta " + ((a.elapsedMs ?? 0) > (b.elapsedMs ?? 0) ? "up" : "down")
          }
        >
          <Difference current={a.elapsedMs} previous={b.elapsedMs} />
        </span>
      </div>
      <b className="focusname">
        {row?.name ?? (a.elapsedMs ? split : "All timed runs")}
      </b>
      {[a, b].map((s, i) => (
        <div className="barline" key={i}>
          <small>{i ? "Previous" : "Current"}</small>
          <SplitBar value={s} max={max} />
          <b>{duration(s.elapsedMs)}</b>
        </div>
      ))}
      <div className="driverstats">
        <div>
          <small>Before start</small>
          {row ? (
            <Difference current={a.beforeMs} previous={b.beforeMs} />
          ) : (
            <strong>{duration(a.beforeMs)}</strong>
          )}
        </div>
        <div>
          <small>After start</small>
          {row ? (
            <Difference current={a.afterMs} previous={b.afterMs} />
          ) : (
            <strong>{duration(a.afterMs)}</strong>
          )}
        </div>
      </div>
      <footer>
        <span>
          {!row
            ? "All timed runs"
            : pre === post
              ? "Equal increases"
              : pre > post
                ? "Most delay is before start"
                : "Most delay is after start"}
        </span>
        <button
          className="go"
          onClick={() =>
            row ? drill("workflow", row.key) : drill("timing", "p90")
          }
        >
          {row ? `View ${nf(a.count)} runs` : "View P90 and above"}{" "}
          <Icon name="arrow-right" size={14} />
        </button>
      </footer>
    </section>
  );
}

export function PerformanceCharts({ data, drill }: Props) {
  const [show, setShow] = useState(true);
  const days = data.daily.length;
  const max = Math.max(
    ...data.daily.map(({ stats: s }) => (show ? s.p90Ms : s.elapsedMs) ?? 0),
    ...data.daily.map((d) => d.stats.elapsedMs ?? 0),
  );
  const step =
    [
      1000, 5000, 10000, 15000, 30000, 60000, 90000, 120000, 300000, 600000,
      900000, 1800000, 3600000,
    ].find((x) => x * 4 >= max) ?? Math.ceil(max / 14400000) * 3600000;
  const pct = (n: number | null) => (25 * (n ?? 0)) / step;
  return (
    <div className="charts">
      <section className="panel trend">
        <div className="title">
          <h3>Daily average</h3>
          <button
            className="comparison"
            aria-pressed={show}
            onClick={() => setShow(!show)}
          >
            <i />
            P90 elapsed
          </button>
        </div>
        <div className="legend">
          <span>
            <i className="dot before" />
            Before start
          </span>
          <span>
            <i className="dot after" />
            After start
          </span>
        </div>
        <div className={"plot" + (days === 30 ? " many" : "")}>
          {[0, 1, 2, 3, 4].map((i) => (
            <div key={i} className="gridline" style={{ bottom: i * 25 + "%" }}>
              <span>{duration(i * step)}</span>
            </div>
          ))}
          {show && (
            <ComparisonLine
              className="line"
              percentages={data.daily.map(({ stats: s }) =>
                s.p90Ms === null ? null : pct(s.p90Ms),
              )}
            />
          )}
          {data.daily.map(({ day, stats: s }, i) => {
            const label = dateLabel(day);
            return (
              <button
                key={day}
                className="col"
                aria-label={`${label} · Average ${duration(s.elapsedMs)} · P90 ${duration(s.p90Ms)} · ${nf(s.count)} runs`}
                onClick={() => drill("day", day)}
              >
                <span
                  className="stack"
                  style={{ height: pct(s.elapsedMs) + "%" }}
                >
                  {!!s.beforeMs && (
                    <i className="before" style={{ flex: s.beforeMs }} />
                  )}
                  {!!s.afterMs && (
                    <i className="after" style={{ flex: s.afterMs }} />
                  )}
                </span>
                {show && s.p90Ms !== null && (
                  <i className="point" style={{ bottom: pct(s.p90Ms) + "%" }} />
                )}
                <span className="daylabel">
                  {days === 7 || i === days - 1 || (i % 5 === 0 && i !== 25)
                    ? label
                    : ""}
                </span>
                <span
                  className="hovercard"
                  style={
                    { "--off": (-100 * i) / (days - 1) + "%" } as CSSProperties
                  }
                >
                  <b>
                    {label} · {s.timed}/{s.count} timed
                  </b>
                  <span>
                    <i className="dot before" />
                    Before start<b>{duration(s.beforeMs)}</b>
                  </span>
                  <span>
                    <i className="dot after" />
                    After start<b>{duration(s.afterMs)}</b>
                  </span>
                  <span>
                    Average<b>{duration(s.elapsedMs)}</b>
                  </span>
                  <span>
                    P90<b>{duration(s.p90Ms)}</b>
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      </section>
      <Driver data={data} drill={drill} />
    </div>
  );
}
