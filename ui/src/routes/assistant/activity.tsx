import { useState } from "react";
import { Link } from "react-router";
import { formatUSD } from "../../app/format";
import { Icon } from "../../app/icon";
import type { Activity } from "../../modules/assistant/activity";
import { sources } from "../../modules/assistant/tools";

export function ActivityCard({
  data,
  projectId,
}: {
  data: Activity;
  projectId: string;
}) {
  const { spend, checks, review } = data,
    paths = sources(projectId);
  const asOf = (spend ?? checks ?? review)?.asOf;
  const [mode, setMode] = useState(spend ? "Spend" : "Review");
  const usd = mode === "Spend";
  const rows = usd
    ? spend?.daily.map((d) => ({ date: d.day, a: d.amount, b: d.previous }))
    : review?.daily.map((d) => ({
        date: d.date,
        a: d.incoming,
        b: d.reviewed,
      }));
  const max = Math.max(
    ...(rows ?? []).flatMap((d) => [Number(d.a), Number(d.b)]),
    usd ? 0.02 : 2,
  );
  const format = (v: string | number | null) =>
    typeof v === "number" ? v.toLocaleString() : formatUSD(v);
  const names = usd ? ["Current", "Previous"] : ["Incoming", "Reviewed"];
  const partial =
    spend &&
    spend.current.partial +
      spend.current.unavailable +
      spend.previous.partial +
      spend.previous.unavailable >
      0;
  if (!spend && !checks && !review)
    return (
      <p className="note">Activity data was unavailable for this answer.</p>
    );
  return (
    <>
      <section className="insight" aria-label="Activity snapshot">
        <div className="insightTitle">
          <b>
            <Icon name="trend" size={16} /> Activity
          </b>
          <span>7 days · UTC</span>
        </div>
        <div className="metrics">
          <div>
            <small>LLM spend</small>
            <span>{formatUSD(spend?.current.amount ?? null)}</span>
            {partial ? (
              <em className="orange">Partial data</em>
            ) : spend && Number(spend.estimated) > 0 ? (
              <em>Includes estimates</em>
            ) : null}
          </div>
          <div>
            <small>Checks completed</small>
            <span>{checks?.completed ?? "—"}</span>
          </div>
          <div>
            <small>Needs review</small>
            <span>{review?.needsReview ?? "—"}</span>
          </div>
        </div>
        {rows && (
          <>
            <div className="chartHead">
              <div className="legend">
                {names.map((n) => (
                  <span key={n}>{n}</span>
                ))}
              </div>
              <div className="switch">
                {["Spend", "Review"].map((m) => (
                  <button
                    key={m}
                    disabled={m === "Spend" ? !spend : !review}
                    aria-pressed={mode === m}
                    onClick={() => setMode(m)}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>
            <div className="plot">
              <div className="axis" aria-hidden="true">
                {[1, 0.5, 0].map((f) => (
                  <div key={f}>
                    <span>
                      {usd ? "$" : ""}
                      {Intl.NumberFormat("en", {
                        notation: "compact",
                        maximumFractionDigits: max < 1 ? 2 : 1,
                      }).format(max * f)}
                    </span>
                  </div>
                ))}
              </div>
              {rows.map((d) => {
                const label = `${d.date} · ${names[0]} ${format(d.a)} · ${names[1]} ${format(d.b)}`;
                return (
                  <div
                    key={d.date}
                    className="bar"
                    tabIndex={0}
                    role="img"
                    aria-label={label}
                  >
                    <div className="bars">
                      <b style={{ height: (100 * Number(d.a)) / max + "%" }} />
                      <i style={{ height: (100 * Number(d.b)) / max + "%" }} />
                    </div>
                    <span className="day">
                      {Number(d.date.slice(5, 7))}/{Number(d.date.slice(8, 10))}
                    </span>
                    <span className="tip">{label}</span>
                  </div>
                );
              })}
            </div>
          </>
        )}
        <small>
          {asOf
            ? "As of " + asOf.slice(0, 16).replace("T", " ") + " UTC"
            : "Last 7 days, UTC"}
          {!projectId && spend
            ? " · Spend includes standalone runs and excludes evals"
            : ""}
          {!spend || !checks || !review ? " · Some sources unavailable" : ""}
        </small>
      </section>
      <div className="sources">
        <strong>Sources</strong>
        {spend && (
          <Link className="sourceLink" to={paths.spend}>
            <Icon name="coins" size={14} />
            Run spend
          </Link>
        )}
        {checks && (
          <Link className="sourceLink" to={paths.checks}>
            <Icon name="checks" size={14} />
            Checks
          </Link>
        )}
        {review && (
          <Link className="sourceLink" to={paths.review}>
            <Icon name="issues" size={14} />
            Review queue
          </Link>
        )}
      </div>
    </>
  );
}
