import type { PublicAPI } from "./client";
import { invalidAPIResponse, requireData } from "./error";
import type { components, operations } from "./generated/public";

export type Performance = components["schemas"]["RunPerformance"];
type Query = NonNullable<
  operations["getRunPerformance"]["parameters"]["query"]
>;
export type PerformanceFilters = Query &
  Required<Pick<Query, "scope" | "days" | "group" | "order">> & { limit: 25 };
export async function getRunPerformance(
  api: PublicAPI,
  query: PerformanceFilters,
  signal: AbortSignal,
) {
  const res = await api.request((client) =>
    client.GET("/v1/run-performance", { params: { query }, signal }),
  );
  const data = requireData(res);
  const { current, previous, daily, items, driver } = data;
  function bad(t: Performance["current"]) {
    const { beforeMs, afterMs, elapsedMs, p90Ms, timed } = t;
    return (
      timed > t.count ||
      [beforeMs, afterMs, elapsedMs, p90Ms].some(
        (v) => (v === null) !== (timed === 0),
      ) ||
      Math.abs((beforeMs ?? 0) + (afterMs ?? 0) - (elapsedMs ?? 0)) > 0.01
    );
  }
  if (
    bad(current) ||
    bad(previous) ||
    daily.length !== query.days ||
    daily.some((d) => bad(d.stats)) ||
    daily.reduce((n, d) => n + d.stats.count, 0) !== current.count ||
    daily.reduce((n, d) => n + d.stats.timed, 0) !== current.timed ||
    data.selected > current.count ||
    items.some((r) =>
      query.group === "run"
        ? !r.run
        : !r.current || bad(r.current) || !r.previous || bad(r.previous),
    ) ||
    (driver &&
      (!driver.current ||
        !driver.previous ||
        bad(driver.current) ||
        bad(driver.previous)))
  ) {
    throw invalidAPIResponse(
      res.response.status,
      "Inconsistent Run timing totals",
    );
  }
  return data;
}
