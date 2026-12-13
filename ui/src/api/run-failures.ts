import { usdUnits } from "../app/format";
import type { PublicAPI } from "./client";
import { invalidAPIResponse, requireData } from "./error";
import type { components, operations } from "./generated/public";

export type FailureOverview = components["schemas"]["RunFailures"];
type Query = NonNullable<operations["getRunFailures"]["parameters"]["query"]>;
export type FailureFilters = Query & {
  days: 7 | 30;
  scope: components["parameters"]["RunAnalyticsScope"];
  limit: 25;
};

export async function getRunFailures(
  api: PublicAPI,
  query: Query,
  signal: AbortSignal,
) {
  const result = await api.request((client) =>
    client.GET("/v1/run-failures", { params: { query }, signal }),
  );
  const data = requireData(result);
  const { failed, daily, causes, spend } = data;
  // Totals cover all matching failures, independently of the visible page.
  if (
    daily.length !== (query.days ?? 7) ||
    daily.reduce((n, d) => n + d.failed, 0) !== failed ||
    causes.reduce((n, c) => n + c.failed, 0) !== failed ||
    causes.reduce((n, c) => n + usdUnits(c.spend.amount ?? "0"), 0n) !==
      usdUnits(spend.amount ?? "0") ||
    causes.reduce((n, c) => n + c.spend.partial, 0) !== spend.partial ||
    causes.reduce((n, c) => n + c.spend.unavailable, 0) !== spend.unavailable ||
    [{ failed, spend }, ...causes].some(
      (c) =>
        c.spend.partial + c.spend.unavailable > c.failed ||
        (c.spend.amount === null) !==
          (c.failed > 0 && c.spend.unavailable === c.failed),
    )
  ) {
    throw invalidAPIResponse(
      result.response.status,
      "Server returned inconsistent Run failure totals",
    );
  }
  return data;
}
