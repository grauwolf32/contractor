import { useState, type ReactNode } from "react";
import { formatUSD as usd } from "../../app/format";
import { period } from "../../ui/analytics-helpers";
import { Icon } from "../../app/icon";
import {
  type Analytics,
  average,
  capital,
  comparable,
  complete,
  full,
  money,
  nf,
  pct,
  sign,
  tone,
  units,
} from "./spend-format";

function Change({
  a,
  b,
  days,
  neutral = false,
}: {
  a: bigint | null;
  b: bigint | null;
  days: number;
  neutral?: boolean;
}) {
  if (a === null || b === null) return <>No comparison</>;
  const diff = a - b;
  const label =
    diff === 0n
      ? "No change"
      : b === 0n
        ? "New"
        : sign(diff) + pct(diff < 0n ? -diff : diff, b);
  return (
    <>
      <strong className={neutral ? "volume" : tone(diff)}>{label}</strong> vs
      prior {days} days
    </>
  );
}

export function SpendSummary({ data, drill }: Analytics) {
  const [expanded, setExpanded] = useState(false);
  const { current: t, previous, failed, daily, reported, estimated } = data;
  const days = daily.length;
  const all = complete(t);
  const canCompare = comparable(data);
  const end = data.asOf ?? daily.at(-1)?.day;
  const card = (
    title: string,
    icon: "money" | "runs" | "avg" | "fail",
    value: string,
    note: ReactNode,
    open: () => void,
  ) => (
    <button className="kpi" onClick={open}>
      <span className="k-label">
        <i className={"ic " + icon}>
          <Icon
            size={16}
            name={
              (
                {
                  money: "coins",
                  avg: "bars",
                  fail: "warning",
                  runs: "runs",
                } as const
              )[icon]
            }
          />
        </i>
        {title}
        <Icon name="chevron-right" size={13} />
      </span>
      <b>{value}</b>
      <small>{note}</small>
    </button>
  );
  return (
    <>
      <section className="summary" aria-label="Period totals">
        {card(
          all ? "Total spend" : "Known spend",
          "money",
          usd(t.amount),
          canCompare ? (
            <Change
              a={units(t.amount)}
              b={units(previous.amount)}
              days={days}
            />
          ) : (
            "Incomplete pricing"
          ),
          () => drill(),
        )}
        {card(
          "Finished runs",
          "runs",
          nf(t.count),
          <Change
            a={BigInt(t.count)}
            b={BigInt(previous.count)}
            days={days}
            neutral
          />,
          () => drill(),
        )}
        {card(
          "Avg. per run",
          "avg",
          money(average(t)),
          canCompare ? (
            <Change a={average(t)} b={average(previous)} days={days} />
          ) : full(t) ? (
            nf(full(t)) + " fully priced runs"
          ) : (
            "No fully priced runs"
          ),
          () => drill("coverage", "complete"),
        )}
        {card(
          "Failed run spend",
          "fail",
          usd(failed.amount),
          nf(failed.count) +
            " failed" +
            (units(t.amount) > 0n && failed.amount !== null
              ? " · " +
                pct(units(failed.amount), units(t.amount)) +
                (all ? "" : " known")
              : ""),
          () => drill("state", "failed"),
        )}
      </section>
      <div className={"pricing" + (all ? "" : " incomplete")}>
        <button
          className="coverage"
          aria-expanded={expanded}
          onClick={() => setExpanded(!expanded)}
        >
          <Icon name={all ? "info" : "alert"} size={15} />
          <span>
            {all
              ? t.count === 1
                ? "1 run priced"
                : "All " + nf(t.count) + " runs priced"
              : nf(full(t)) +
                " fully priced · " +
                nf(t.partial) +
                " partial · " +
                nf(t.unavailable) +
                " unpriced"}
            {reported !== null && " · Reported " + usd(reported)}
            {estimated !== null && " · Estimated " + usd(estimated)}
          </span>
          <Icon name="chevron-down" size={14} />
        </button>
        {end && <span>{period(end, days)}</span>}
      </div>
      {expanded && (
        <section className="explain">
          <div>
            <b>How spend is counted</b>
            <p>
              Each retained run counts once by finish date, including all
              attempts. Partial runs contribute their known amount. Missing
              prices stay unknown. Averages use fully priced runs. Cost
              comparisons require complete pricing in both periods.
            </p>
            <p>
              {end && <>Previous period · {period(end, days, true)}. </>}
              Providers report charges and the gateway estimates costs using
              model rates.
            </p>
            <p>
              Known cost · {t.amount === null ? "Unavailable" : usd(t.amount)}
            </p>
            {t.amount !== null && (
              <details>
                <summary>Exact known cost</summary>
                <code>{t.amount} USD</code>
              </details>
            )}
          </div>
          <div className="quick">
            <button onClick={() => drill("coverage", "complete")}>
              Complete · {nf(full(t))}
            </button>
            <button onClick={() => drill("coverage", "partial")}>
              Partial · {nf(t.partial)}
            </button>
            <button onClick={() => drill("coverage", "unavailable")}>
              Unpriced · {nf(t.unavailable)}
            </button>
            {(["reported", "estimated"] as const).map((s) => (
              <button key={s} onClick={() => drill("source", s)}>
                {capital(s)} <Icon name="arrow-right" size={13} />
              </button>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
