import { useState } from "react";
import { Link } from "react-router";
import type { Efficiency } from "../../api/review-analytics";
import { formatNumber as nf, formatUSD, usdUnits } from "../../app/format";
import { Icon } from "../../app/icon";
import { auditPresetLabel } from "../../modules/checks/labels";
import { period } from "../../ui/analytics-helpers";
import { Coverage, Metric } from "../../ui/analytics";
import { Ring, Delta, Tabs } from "../../widgets/analytics/dashboard";
import { percent, shares, type Filters } from "../../widgets/analytics/filters";
import { average, complete, change, pending, type Drill } from "./efficiency";

type Props = { data: Efficiency; drill: Drill; filters: Filters };
export function EfficiencySummary({ data: d, drill, filters: f }: Props) {
  const a = d.current,
    b = d.previous,
    full = complete(a),
    priced = a.checks - a.partial - a.unavailable;
  function delta(mean = false) {
    const v = change(a, b, mean);
    return (
      <>
        <Delta diff={v} format={(n) => n.toFixed(1) + "%"} />
        {v !== null && " vs prior " + f.days + "d"}
      </>
    );
  }
  return (
    <>
      <div className="summary">
        <Metric
          name={full ? "LLM spend" : "Known spend"}
          icon="coins"
          color="money"
          value={formatUSD(a.amount)}
          onClick={() => drill()}
        >
          {full ? delta() : priced + " of " + a.checks + " fully priced"}
        </Metric>
        <Metric
          name="Cost / check"
          icon="bars"
          color="teal"
          value={average(a, a.checks)}
          onClick={() => drill(undefined, "", "mean")}
        >
          {full ? delta(true) : "Incomplete pricing"}
        </Metric>
        <Metric
          name="Confirmed"
          icon="goal"
          color="avg"
          value={nf(a.confirmed)}
          onClick={() => drill("confirmed")}
        >
          {nf(a.contributors)} {a.contributors === 1 ? "check" : "checks"}{" "}
          contributed
        </Metric>
        <Metric
          name="Cost / confirmed"
          icon="trend"
          color="gold"
          value={average(a, a.confirmed)}
          onClick={() => drill(undefined, "", "unit")}
        >
          {!full
            ? "Incomplete pricing"
            : a.confirmed
              ? "To date · " + nf(pending(a)) + " pending"
              : "No confirmations"}
        </Metric>
      </div>
      <Coverage
        warn={!full || d.unattributed > 0}
        title={
          period(d.asOf, f.days) +
          " · " +
          nf(a.checks) +
          (a.checks === 1 ? " finished check · " : " finished checks · ") +
          nf(priced) +
          " priced" +
          (d.unattributed
            ? " · " +
              nf(d.unattributed) +
              (d.unattributed === 1
                ? " unattributed issue"
                : " unattributed issues")
            : "")
        }
        extra={"USD · LLM only" + (a.estimated ? " · Includes estimates" : "")}
      >
        <b>What counts toward efficiency</b>
        <p>Previous period · {period(d.asOf, f.days, true)}</p>
        <p>
          All checks that ended in the period contribute, including failed and
          cancelled checks. Each check includes its child runs once. {a.partial}{" "}
          have partial prices, {a.unavailable} have no price and {a.estimated}{" "}
          include estimates. Cost ratios require complete prices.
        </p>
        <p>
          Each current decision counts once for the check that first contributed
          the issue. Review analytics uses decision dates. {d.unattributed}{" "}
          issues linked to these checks lack a reliable original attribution and
          are excluded. Review coverage excludes unreviewed informational items.
        </p>
        {!full && (
          <button className="go" onClick={() => drill("incomplete")}>
            View incomplete prices →
          </button>
        )}
      </Coverage>
    </>
  );
}

function Comparison({ data: d, drill }: Props) {
  const [mode, setMode] = useState("Check type");
  const type = mode === "Check type",
    rows = (type ? d.types : d.byProject).slice(0, 5);
  const total = d.current,
    full = complete(total);
  const spend = shares(
    rows.map((r) => usdUnits(r.totals.amount ?? "0")),
    usdUnits(total.amount ?? "0"),
  );
  const confirmations = shares(
    rows.map((r) => r.totals.confirmed),
    total.confirmed,
  );
  return (
    <section className="panel trend compare">
      <div className="title">
        <h3>{full ? "Spend" : "Known spend"} vs confirmations</h3>
        <Tabs
          name="Compare by"
          active={mode}
          select={setMode}
          options={["Check type", "Project"]}
        />
      </div>
      <div className="legend">
        <span>
          <i className="swatch blue" />
          {full ? "Spend" : "Known spend"} share
        </span>
        <span>
          <i className="swatch teal" />
          Confirmation share
        </span>
      </div>
      <div className="compares">
        {rows.map((r, i) => {
          const t = r.totals;
          return (
            <button
              key={r.key}
              className="compare-row"
              onClick={() => drill(type ? "type" : "project", r.key)}
            >
              <span className="rname">
                <b>{type ? auditPresetLabel(r.name) : r.name}</b>
                <small>
                  {nf(t.checks)} {t.checks === 1 ? "check" : "checks"}
                </small>
              </span>
              <span className="bars">
                {[t.amount === null ? "—" : spend[i], confirmations[i]].map(
                  (v, j) => (
                    <span key={j}>
                      <i>
                        <em style={{ width: v === "—" ? "0" : v }} />
                      </i>
                      <b>{v}</b>
                    </span>
                  ),
                )}
              </span>
              <span className="rname">
                <b>
                  {formatUSD(t.amount)}
                  {!complete(t) && t.amount !== null ? "*" : ""}
                </b>
                <small>{nf(t.confirmed)} confirmed</small>
              </span>
              <Icon name="chevron-right" size={14} />
            </button>
          );
        })}
      </div>
      {rows.reduce((n, r) => n + r.totals.checks, 0) < total.checks && (
        <small>Top {rows.length} by known spend · shares of all groups</small>
      )}
    </section>
  );
}

export function EfficiencyCharts(props: Props) {
  const { data: d, filters: f } = props;
  const a = d.current,
    open = pending(a),
    all = a.reviewed + open;
  const q = new URLSearchParams({
    view: "review",
    group: "cohort",
    days: String(f.days),
  });
  if (f.projectId) q.set("projectId", f.projectId);
  const leader = d.types.reduce<(typeof d.types)[number] | undefined>(
    (best, r) => (!best || pending(r.totals) > pending(best.totals) ? r : best),
    undefined,
  );
  return (
    <div className="charts">
      <Comparison {...props} />
      <section className="panel driver checksSide">
        <div className="title">
          <h3>Review coverage</h3>
          <span className="label">
            {nf(a.reviewed)} of {nf(all)}
          </span>
        </div>
        <Ring
          label="Reviewed"
          value={percent(a.reviewed, all)}
          rows={[
            { label: "Reviewed", color: "teal", count: a.reviewed },
            { label: "Needs review", color: "blue", count: a.review },
            { label: "Needs evidence", color: "yellow", count: a.evidence },
          ]}
        />
        {open > 0 && (
          <div className="callout">
            <Icon name="hourglass" size={17} />
            <div>
              <b>Cost per confirmation may change</b>
              <p>
                {leader && pending(leader.totals)
                  ? auditPresetLabel(leader.name) +
                    " accounts for " +
                    nf(pending(leader.totals)) +
                    " of " +
                    nf(open) +
                    (open === 1 ? " pending issue." : " pending issues.")
                  : "Pending decisions may change the result."}
              </p>
            </div>
          </div>
        )}
        <footer>
          <span>
            {nf(open)} pending {open === 1 ? "issue" : "issues"}
          </span>
          {open > 0 && (
            <Link className="go" to={"/issues?" + q.toString()}>
              Review issues <Icon name="arrow-right" size={14} />
            </Link>
          )}
        </footer>
      </section>
    </div>
  );
}
