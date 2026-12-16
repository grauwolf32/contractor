import type { PublicAPI } from "../../api/client";
import { getRunSpend, type Spend } from "../../api/run-spend";
import { getEfficiency, getReview } from "../../api/review-analytics";

function money({ amount, count, partial, unavailable }: Spend["current"]) {
  return { amount, count, partial, unavailable };
}
// Only aggregate counts, dates and the leading project rows are sent.
// In particular, never forward review rows, descriptions, labels or targets.
export async function readActivity(
  api: PublicAPI,
  projectId: string,
  signal: AbortSignal,
) {
  const common = { days: 7, ...(projectId ? { projectId } : {}) } as const;
  const [spend, checks, review] = await Promise.allSettled([
    getRunSpend(
      api,
      {
        ...common,
        scope: "project",
        group: "project",
        order: "spend",
        limit: 25,
      },
      signal,
    ),
    getEfficiency(
      api,
      { ...common, group: "type", order: "spend", limit: 10 },
      signal,
    ),
    getReview(
      api,
      { ...common, group: "open", order: "oldest", limit: 10 },
      signal,
    ),
  ]);
  signal.throwIfAborted();
  const s = spend.status === "fulfilled" ? spend.value : null;
  const c = checks.status === "fulfilled" ? checks.value : null;
  const r = review.status === "fulfilled" ? review.value : null;
  return {
    period: "7 days through today UTC vs the previous 7 through the same time",
    spend: s
      ? {
          asOf: s.asOf,
          unit: "USD",
          scope: projectId
            ? "project"
            : "projects and standalone, excluding evals",
          current: money(s.current),
          previous: money(s.previous),
          estimated: s.estimated,
          reported: s.reported,
          daily: s.daily.map(({ day, amount, previous, count }) => ({
            day,
            amount,
            previous,
            count,
          })),
          leading: projectId
            ? []
            : s.items.slice(0, 5).map((row) => ({
                name: row.name,
                current: money(row.current),
                previous: money(row.previous),
              })),
        }
      : null,
    checks: c
      ? {
          asOf: c.asOf,
          completed: c.current.checks,
          previous: c.previous.checks,
        }
      : null,
    review: r
      ? {
          asOf: r.asOf,
          needsReview: r.review,
          needsEvidence: r.evidence,
          daily: r.daily.map(({ date, incoming, reviewed }) => ({
            date,
            incoming,
            reviewed,
          })),
        }
      : null,
  };
}
export type Activity = Awaited<ReturnType<typeof readActivity>>;
export function sources(projectId: string) {
  const filter = projectId ? "&projectId=" + encodeURIComponent(projectId) : "";
  return {
    spend: "/runs?view=spend&days=7" + filter,
    checks: "/checks?view=efficiency&days=7" + filter,
    review: "/issues?view=review&days=7" + filter,
  };
}
