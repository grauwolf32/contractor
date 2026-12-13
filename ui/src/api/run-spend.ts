import { usdUnits } from "../app/format";
import type { PublicAPI } from "./client";
import { invalidAPIResponse, requireData } from "./error";
import type { components, operations } from "./generated/public";

export type Spend = components["schemas"]["RunSpend"];
type Query = NonNullable<operations["getRunSpend"]["parameters"]["query"]>;
export type SpendFilters = Query &
  Required<Pick<Query, "scope" | "days" | "group" | "order">> & { limit: 25 };

function sum(values: (string | null)[]) {
  return values.reduce((n, value) => n + usdUnits(value ?? "0"), 0n);
}
function invalid(t: Spend["current"]) {
  const full = t.count - t.partial - t.unavailable;
  return (
    full < 0 ||
    (t.amount === null) !== (t.count > 0 && t.count === t.unavailable) ||
    usdUnits(t.completeAmount) > usdUnits(t.amount ?? "0") ||
    (t.partial === 0 &&
      usdUnits(t.completeAmount) !== usdUnits(t.amount ?? "0"))
  );
}

export async function getRunSpend(
  api: PublicAPI,
  query: SpendFilters,
  signal: AbortSignal,
) {
  const result = await api.request((client) =>
    client.GET("/v1/run-spend", { params: { query }, signal }),
  );
  const data = requireData(result);
  const { current, previous, daily, items, selection, failed, driver } = data;
  const total = usdUnits(current.amount ?? "0");
  if (
    daily.length !== query.days ||
    daily.reduce((n, d) => n + d.count, 0) !== current.count ||
    daily.some(
      (d) =>
        sum([d.succeeded, d.failed, d.cancelled]) !== usdUnits(d.amount ?? "0"),
    ) ||
    sum(daily.map((d) => d.amount)) !== total ||
    sum(daily.map((d) => d.previous)) !== usdUnits(previous.amount ?? "0") ||
    sum(daily.map((d) => d.failed)) !== usdUnits(failed.amount ?? "0") ||
    sum([data.reported, data.estimated]) !== total ||
    selection.count > current.count ||
    failed.count > current.count ||
    [current, previous, selection, failed].some(invalid) ||
    (driver && (invalid(driver.current) || invalid(driver.previous))) ||
    items.some(
      (row) =>
        invalid(row.current) ||
        invalid(row.previous) ||
        (query.group === "run") !== !!row.run,
    )
  ) {
    throw invalidAPIResponse(
      result.response.status,
      "Server returned inconsistent Run spend totals",
    );
  }
  return data;
}
