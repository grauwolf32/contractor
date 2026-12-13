import { Link } from "react-router";
import type { FailureOverview } from "../../api/run-failures";
import type { Spend } from "../../api/run-spend";
import type { Performance } from "../../api/run-performance";
import { formatUSDUnits, usdUnits } from "../../app/format";
import { duration } from "../../ui/analytics-helpers";
import { complete, nf } from "./spend-format";

function describe(
  v: number | Spend["current"] | Performance["current"] | undefined,
) {
  if (v === undefined) return "No runs";
  if (typeof v === "number")
    return nf(v) + (v === 1 ? " failure" : " failures");
  const metric =
    "amount" in v
      ? v.amount === null
        ? "Unpriced"
        : formatUSDUnits(usdUnits(v.amount)) + (complete(v) ? "" : " known")
      : "P90 " + duration(v.p90Ms);
  return nf(v.count) + (v.count === 1 ? " run · " : " runs · ") + metric;
}

export function ScopeBreakdown({
  split,
}: {
  split: FailureOverview["byScope"] | Spend["byScope"] | Performance["byScope"];
}) {
  if (!split) return null;
  return (
    <section className="runs-by-scope" aria-label="By scope">
      <strong>By scope</strong>
      <span>
        Projects <b>{describe(split.project)}</b>
      </span>
      <span>
        Evals <b>{describe(split.eval)}</b>
      </span>
      <Link to="/evals/leaderboard">Eval leaderboard →</Link>
    </section>
  );
}
