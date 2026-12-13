import type { PublicAPI } from "./client";
import { invalidAPIResponse, requireData } from "./error";
import type { components, operations } from "./generated/public";

export type Review = components["schemas"]["ReviewAnalytics"];
export type Efficiency = components["schemas"]["CheckEfficiency"];
export type ReviewQuery = NonNullable<
  operations["getReviewAnalytics"]["parameters"]["query"]
>;
export type EfficiencyQuery = NonNullable<
  operations["getCheckEfficiency"]["parameters"]["query"]
>;

export async function getReview(
  api: PublicAPI,
  query: ReviewQuery,
  signal: AbortSignal,
) {
  const res = await api.request((client) =>
    client.GET("/v1/review-analytics", { params: { query }, signal }),
  );
  const d = requireData(res),
    a = d.current;
  if (
    d.daily.length !== query.days ||
    d.daily.reduce((n, x) => n + x.incoming, 0) !== a.incoming ||
    d.daily.reduce((n, x) => n + x.reviewed, 0) !==
      a.confirmed + a.duplicate + a.rejected ||
    d.matrix.reduce((n, x) => n + x.count, 0) > a.confirmed ||
    d.ages.reduce((n, x) => n + x.review + x.evidence, 0) !==
      d.review + d.evidence ||
    (query.group === "cohort" && d.selected !== d.cohortOpen) ||
    d.items.length > d.selected
  )
    throw invalidAPIResponse(res.response.status, "Inconsistent review totals");
  return d;
}

export async function getEfficiency(
  api: PublicAPI,
  query: EfficiencyQuery,
  signal: AbortSignal,
) {
  const res = await api.request((client) =>
    client.GET("/v1/check-efficiency", { params: { query }, signal }),
  );
  const d = requireData(res);
  if (
    [
      d.current,
      d.previous,
      ...[...d.types, ...d.byProject, ...d.items].map((r) => r.totals),
    ].some(
      (t) =>
        t.partial + t.unavailable > t.checks ||
        (t.amount === null) !== (t.checks === t.unavailable) ||
        t.confirmed > t.reviewed ||
        t.contributors > Math.min(t.checks, t.confirmed),
    ) ||
    d.items.length > d.selected ||
    d.selected > d.current.checks
  )
    throw invalidAPIResponse(
      res.response.status,
      "Inconsistent efficiency totals",
    );
  return d;
}
