import type { Efficiency } from "../../api/evals";
import { Coverage, Metric, Difference } from "../../ui/analytics";
import {
  value,
  type Totals,
  type Measure,
  keys,
  rate,
  priced,
  usable,
  display,
} from "./efficiency-data";
export function Change({ t, k }: { t: Totals; k: Measure }) {
  if (!usable(t, k)) return <span className="caution">Incomplete</span>;
  if (k === "time")
    return <Difference current={t.b.medianMs} previous={t.a.medianMs} />;
  const a = value(t, k, "a"),
    b = value(t, k, "b");
  if (a === null || b === null || (!a && k !== "pass")) return <>—</>;
  const diff =
    k === "pass"
      ? (100 * (t.b.passed - t.a.passed)) / t.count
      : (100 * Number(b - a)) / Number(a);
  const label =
    Math.abs(diff) > 0 && Math.abs(diff) < 0.05 ? "<0.1" : rate(Math.abs(diff));
  return (
    <strong
      className={
        diff === 0 ? "muted" : diff > 0 === (k === "pass") ? "good" : "bad"
      }
    >
      {diff > 0 ? "+" : diff < 0 ? "−" : ""}
      {label}
      {k === "pass" ? " pp" : "%"}
    </strong>
  );
}
export function EfficiencySummary({
  data,
  select,
  gaps,
}: {
  data: Efficiency;
  select: (k: Measure) => void;
  gaps: () => void;
}) {
  const t = data.total;
  const basis =
    t.reported && t.estimated
      ? "Mixed prices"
      : t.estimated
        ? "Estimated prices"
        : t.reported
          ? "Reported prices"
          : "";
  return (
    <>
      <div className="summary">
        {keys.map((k) => (
          <Metric
            key={k}
            name={
              {
                cost: "Cost per pass",
                pass: "End-to-end pass",
                time: "Median time",
                spend: priced(t) ? "LLM spend" : "Known spend",
              }[k]
            }
            icon={
              k === "cost"
                ? "coins"
                : k === "pass"
                  ? "goal"
                  : k === "time"
                    ? "clock"
                    : "bars"
            }
            color={
              { cost: "money", pass: "avg", time: "teal", spend: "gold" }[k]
            }
            value={display(t, k, "b")}
            onClick={() => select(k)}
          >
            {k === "cost" && !usable(t, k) ? (
              priced(t) ? (
                "Unresolved outcomes"
              ) : (
                "Missing prices"
              )
            ) : k === "cost" && (!t.a.passed || !t.b.passed) ? (
              !t.a.passed && !t.b.passed ? (
                "No passes"
              ) : !t.a.passed ? (
                "No baseline passes"
              ) : (
                "No candidate passes"
              )
            ) : k === "time" && !t.timed ? (
              "No comparable times"
            ) : k === "spend" && !priced(t) ? (
              "A known " + display(t, k, "a")
            ) : (
              <>
                <Change t={t} k={k} /> vs {display(t, k, "a")}
              </>
            )}
          </Metric>
        ))}
      </div>
      <Coverage
        title={`${t.count} matched pairs · ${t.priced} priced · ${t.timed} timed${basis ? " · " + basis : ""}`}
        extra="Candidate B vs baseline A"
        warn={!!(t.gaps || t.unresolved)}
      >
        <b>Matched cases in this experiment</b>
        <p>
          Each pair is one case and sample. Pass rates include all expected
          results in the denominator. A regression means A passed and B failed.
          A gain is the reverse. Unresolved pairs stay separate.
        </p>
        <p>
          Total LLM spend in USD includes failed executions. Cost per pass
          divides spend by end-to-end passes. A: {display(t, "spend", "a")}{" "}
          across {t.a.passed} passes. B: {display(t, "spend", "b")} across{" "}
          {t.b.passed} passes. Missing prices suppress savings. Median duration
          uses only comparable pairs.
        </p>
        {!!t.gaps && (
          <div className="quick">
            <button onClick={gaps}>View {t.gaps} data gaps →</button>
          </div>
        )}
      </Coverage>
    </>
  );
}
