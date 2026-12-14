import { Fragment, useState, type CSSProperties } from "react";
import type { Review, ReviewQuery } from "../../api/review-analytics";
import { Icon } from "../../app/icon";
import { DASHBOARD_REFRESH_MS } from "../../app/dashboard-polling";
import { formatNumber as nf } from "../../app/format";
import { ComparisonLine } from "../../ui/comparison-line";
import { Coverage, Metric } from "../../ui/analytics";
import { Ring, Delta, Tabs } from "../../widgets/analytics/dashboard";
import { dateLabel } from "../../ui/analytics-helpers";
import { elapsed, percent } from "../../widgets/analytics/filters";

type Props = {
  data: Review;
  drill: (g: NonNullable<ReviewQuery["group"]>, value?: string) => void;
};
const closed = (a: Review["current"]) => a.confirmed + a.rejected + a.duplicate;
const binary = (a: Review["current"]) => a.confirmed + a.rejected;

export function ReviewSummary({
  data: d,
  drill,
  pinned,
  failed,
}: Props & { pinned: boolean; failed: boolean }) {
  const a = d.current,
    b = d.previous,
    n = binary(a),
    prev = binary(b),
    days = d.daily.length;
  // Use the returned buckets, even during a rolling UI/Server upgrade.
  const first = d.daily[0]!.date,
    last = d.daily[days - 1]!.date;
  const dateRange = (offset: number) =>
    dateLabel(first, offset) + " – " + dateLabel(last, offset);
  const updated = new Date(d.asOf).toISOString();
  const throughToday = last === updated.slice(0, 10);
  const status = failed
    ? "Refresh failed"
    : pinned
      ? "Auto-refresh paused"
      : "Auto-refresh " + DASHBOARD_REFRESH_MS / 1000 + "s";
  const change =
    a.medianSeconds !== undefined && b.medianSeconds !== undefined
      ? a.medianSeconds - b.medianSeconds
      : null;
  return (
    <>
      <div className="summary">
        <Metric
          name="Confirmation rate"
          icon="goal"
          color="avg"
          value={percent(a.confirmed, n)}
          onClick={() => drill("binary")}
        >
          {n ? (
            <>
              {nf(a.confirmed)} of {nf(n)} ·{" "}
              <Delta
                positive
                diff={
                  prev ? 100 * (a.confirmed / n - b.confirmed / prev) : null
                }
                format={(v) => v.toFixed(1) + " pp"}
              />
            </>
          ) : (
            "No binary decisions"
          )}
        </Metric>
        <Metric
          name="Time to decision"
          icon="clock"
          color="teal"
          value={elapsed(a.medianSeconds)}
          onClick={() => drill("timed")}
        >
          <Delta diff={change} format={elapsed} />
          {change !== null && " vs prior " + days + "d"}
        </Metric>
        <Metric
          name="Open backlog"
          icon="hourglass"
          color="gold"
          value={nf(d.review + d.evidence)}
          onClick={() => drill("open")}
        >
          <strong className="bad">{nf(d.aged)}</strong> aged 7+ days
        </Metric>
        <Metric
          name="Decisions"
          icon="workflow"
          color="money"
          value={nf(closed(a))}
          onClick={() => drill("decisions")}
        >
          <Delta positive diff={closed(a) - closed(b)} format={nf} /> vs prior{" "}
          {days}d
        </Metric>
      </div>
      <Coverage
        warn={a.timed < closed(a)}
        title={dateRange(0) + " UTC" + (throughToday ? " · Today so far" : "")}
        extra={status + " · As of " + updated.slice(11, 19) + " UTC"}
      >
        <b>How to read these numbers</b>
        <p>
          Confirmation rate uses confirmed and rejected issues. Decisions also
          include duplicates. Time to decision is the median from creation to
          the latest final decision ({a.timed} valid times). Reopened issues
          leave the decided group. Earlier changes of mind cannot be
          reconstructed.
        </p>
        <p>
          Incoming counts issues created during the period. Backlog includes all
          ages. Both exclude unreviewed informational items. All combines
          incoming, decisions and open issues once. The previous period was{" "}
          {dateRange(-days)} UTC
          {throughToday && ", ending at the same time of day"}. Only confirmed
          issues with both ratings appear in the severity matrix.
        </p>
      </Coverage>
    </>
  );
}

function Incoming({ data: d, drill }: Props) {
  const [mode, setMode] = useState("Both");
  const days = d.daily.length,
    showBars = mode !== "Reviewed",
    showLine = mode !== "Incoming";
  const step = Math.max(
    1,
    Math.ceil(
      Math.max(
        ...d.daily.map((x) =>
          Math.max(showBars ? x.incoming : 0, showLine ? x.reviewed : 0),
        ),
      ) / 4,
    ),
  );
  const scale = (n: number) => (25 * n) / step;
  return (
    <section className="panel trend">
      <div className="title">
        <h3>Incoming vs reviewed</h3>
        <Tabs
          name="Activity series"
          active={mode}
          select={setMode}
          options={["Both", "Incoming", "Reviewed"]}
        />
      </div>
      <div className="legend">
        <span>
          <i className="swatch blue" /> Incoming <b>{nf(d.current.incoming)}</b>
        </span>
        <span>
          <i className="linekey" /> Reviewed <b>{nf(closed(d.current))}</b>
        </span>
      </div>
      <div className={"plot" + (days === 30 ? " many" : "")}>
        {[0, 1, 2, 3, 4].map((i) => (
          <div key={i} className="gridline" style={{ bottom: i * 25 + "%" }}>
            <span>{nf(i * step)}</span>
          </div>
        ))}
        {showLine && (
          <ComparisonLine
            className="line"
            percentages={d.daily.map((x) => scale(x.reviewed))}
          />
        )}
        {d.daily.map(({ date, incoming, reviewed }, i) => (
          <button
            key={date}
            className="col"
            aria-label={
              date + ", " + incoming + " incoming and " + reviewed + " reviewed"
            }
            onClick={() => drill("day", date)}
          >
            {showBars && (
              <span
                className="ibar"
                style={{ height: scale(incoming) + "%" }}
              />
            )}
            {showLine && (
              <i className="point" style={{ bottom: scale(reviewed) + "%" }} />
            )}
            <span className="daylabel">{dateLabel(date)}</span>
            <span
              className="hovercard"
              style={
                {
                  "--off":
                    Math.max(-100, Math.min(0, 40 - (180 * (i + 0.5)) / days)) +
                    "%",
                } as CSSProperties
              }
            >
              <b>{dateLabel(date)} · UTC</b>
              <span>
                <i className="swatch blue" />
                Incoming<b>{nf(incoming)}</b>
              </span>
              <span>
                <i className="swatch teal" />
                Reviewed<b>{nf(reviewed)}</b>
              </span>
            </span>
          </button>
        ))}
      </div>
    </section>
  );
}
const levels = ["critical", "high", "medium", "low", "informational"];
const names = ["Critical", "High", "Medium", "Low", "Info"];
function Matrix({ data: d, drill }: Props) {
  const total = d.matrix.reduce((n, x) => n + x.count, 0),
    matches = d.matrix.reduce(
      (n, x) => n + (x.suggested === x.analyst ? x.count : 0),
      0,
    );
  const max = Math.max(1, ...d.matrix.map((x) => x.count));
  return (
    <section className="panel trend">
      <div className="title">
        <h3>AI vs analyst severity</h3>
        <button className="go" onClick={() => drill("changed")}>
          {nf(total - matches)} changed <Icon name="arrow-right" size={14} />
        </button>
      </div>
      <div className="captions">
        <span>
          {total ? (
            <>
              <b>{Math.round((100 * matches) / total)}%</b> · {nf(matches)} of{" "}
              {nf(total)} matched
            </>
          ) : d.current.confirmed ? (
            "No comparable ratings"
          ) : (
            "No confirmed issues in this period"
          )}
          {d.current.confirmed > total &&
            " · " +
              (d.current.confirmed - total) +
              (d.current.confirmed - total === 1
                ? " missing rating"
                : " missing ratings")}
        </span>
        <span>Analyst →</span>
      </div>
      <div className="matrix">
        <small>AI ↓</small>
        {names.map((n) => (
          <span key={n}>
            <span>{n}</span>
            <abbr title={n}>{n[0]}</abbr>
          </span>
        ))}
        {levels.map((a, i) => (
          <Fragment key={a}>
            <span className="axis">{names[i]}</span>
            {levels.map((h, j) => {
              const n =
                d.matrix.find((x) => x.suggested === a && x.analyst === h)
                  ?.count ?? 0;
              const label =
                "AI " +
                names[i] +
                " to analyst " +
                names[j] +
                ", " +
                n +
                " issues";
              return n ? (
                <button
                  key={h}
                  title={label}
                  aria-label={label}
                  onClick={() => drill("cell", a + ":" + h)}
                  className={
                    "heat " + (i === j ? "teal" : i < j ? "blue" : "yellow")
                  }
                  style={
                    {
                      "--weight": 15 + 20 * Math.sqrt(n / max) + "%",
                    } as CSSProperties
                  }
                >
                  {nf(n)}
                </button>
              ) : (
                <span key={h} title={label} className="heat zero">
                  ·
                </span>
              );
            })}
          </Fragment>
        ))}
      </div>
      <div className="heat-legend">
        <span>
          <i className="swatch teal" />
          Matched
        </span>
        <span>
          <i className="swatch blue" />
          Lowered
        </span>
        <span>
          <i className="swatch yellow" />
          Raised
        </span>
      </div>
    </section>
  );
}
const ageBands = {
  day: "Under 24h",
  three: "1–3 days",
  week: "3–7 days",
  two: "7–14 days",
  older: "14+ days",
};
function Backlog({ data: d, drill }: Props) {
  const [mode, setMode] = useState("Age");
  const age = mode === "Age",
    groups = age
      ? Object.entries(ageBands).map(([key, name]) => ({
          ...(d.ages.find((x) => x.key === key) ?? { review: 0, evidence: 0 }),
          key,
          name,
        }))
      : d.backlog;
  const max = Math.max(1, ...groups.map((g) => g.review + g.evidence));
  return (
    <section className="panel driver aging">
      <div className="title">
        <h3>Open backlog</h3>
        <Tabs
          name="Group backlog"
          options={["Age", "Project"]}
          active={mode}
          select={setMode}
        />
      </div>
      <div className="heat-legend">
        <button onClick={() => drill("review")}>
          <i className="swatch blue" /> Review · {nf(d.review)}
        </button>
        <button onClick={() => drill("evidence")}>
          <i className="swatch yellow" /> Evidence · {nf(d.evidence)}
        </button>
      </div>
      <div className="agers">
        {groups.map((g) => (
          <button
            key={g.key}
            className="agegroup"
            onClick={() => drill(age ? "age" : "project", g.key)}
            title={
              g.name +
              " · " +
              g.review +
              " awaiting review, " +
              g.evidence +
              " need evidence"
            }
          >
            <span>{g.name}</span>
            <span className="agebar">
              <i style={{ width: percent(g.review, max) }} />
              <i style={{ width: percent(g.evidence, max) }} />
            </span>
            <b>{nf(g.review + g.evidence)}</b>
          </button>
        ))}
        {!age &&
          groups.reduce((n, g) => n + g.evidence + g.review, 0) <
            d.review + d.evidence && (
            <small>Top {groups.length} projects by open issues</small>
          )}
      </div>
      <footer>
        <span>{nf(d.priority)} suggested high or critical</span>
        <button className="go" onClick={() => drill("priority")}>
          Review <Icon name="arrow-right" size={14} />
        </button>
      </footer>
    </section>
  );
}

export function ReviewCharts({ data: d, drill }: Props) {
  return (
    <div className="charts">
      <Incoming data={d} drill={drill} />
      <section className="panel driver">
        <div className="title">
          <h3>Decision breakdown</h3>
          <button className="go" onClick={() => drill("decisions")}>
            All decisions <Icon name="arrow-right" size={14} />
          </button>
        </div>
        <Ring
          value={nf(closed(d.current))}
          label="Decisions"
          rows={[
            {
              label: "Confirmed",
              color: "green",
              count: d.current.confirmed,
              action: () => drill("confirmed"),
            },
            {
              label: "Rejected",
              color: "gray",
              count: d.current.rejected,
              action: () => drill("rejected"),
            },
            {
              label: "Duplicate",
              color: "violet",
              count: d.current.duplicate,
              action: () => drill("duplicate"),
            },
          ]}
        />
        <footer>
          <span>Waiting for evidence</span>
          <button className="go" onClick={() => drill("evidence")}>
            {nf(d.evidence)} {d.evidence === 1 ? "issue" : "issues"}{" "}
            <Icon name="arrow-right" size={14} />
          </button>
        </footer>
      </section>
      <Matrix data={d} drill={drill} />
      <Backlog data={d} drill={drill} />
    </div>
  );
}
