import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { dashboardPolling } from "../../app/dashboard-polling";
import {
  getEfficiency,
  type EfficiencyQuery,
} from "../../api/review-analytics";
import {
  formatNumber as nf,
  formatShortDateTime,
  formatUSD,
} from "../../app/format";
import { Icon } from "../../app/icon";
import { ContextLink } from "../../app/context-navigation";
import { Cell } from "../../ui/analytics";
import { auditPresetLabel } from "../../modules/checks/labels";
import { Dashboard, Breakdown, Tabs } from "../../widgets/analytics/dashboard";
import { useDashboardFilters } from "../../widgets/analytics/filters";
import { average, pending, complete, type Row, type Drill } from "./efficiency";
import { EfficiencySummary, EfficiencyCharts } from "./efficiency-charts";

const groups = { type: "Check types", project: "Projects", check: "Checks" };
const sorts = {
  spend: "LLM spend",
  mean: "Cost / check",
  confirmed: "Confirmed",
  unit: "Cost / confirmed",
  coverage: "Reviewed",
  pending: "Pending",
};
const facets = ["type", "project", "open", "confirmed", "incomplete"] as const;
const labels = {
  open: "Pending review",
  confirmed: "With confirmations",
  incomplete: "Incomplete pricing",
};
type Group = keyof typeof groups;
function DetailRow({
  row: r,
  group,
  drill,
}: {
  row: Row;
  group: Group;
  drill: Drill;
}) {
  const [open, setOpen] = useState(false);
  const t = r.totals,
    all = t.reviewed + pending(t),
    coverage = all ? Math.round((t.reviewed * 100) / all) + "%" : "—";
  const check = group === "check",
    label = group === "project" ? r.name : auditPresetLabel(r.name);
  return (
    <>
      <button
        className="data-row costrow"
        aria-expanded={check ? open : undefined}
        onClick={() =>
          group === "check" ? setOpen(!open) : drill(group, r.key)
        }
      >
        {check ? (
          <span className="rname">
            <b>{label}</b>
            <small>
              {r.projectName} ·{" "}
              {r.key.length > 17
                ? r.key.slice(0, 8) + "…" + r.key.slice(-5)
                : r.key}
              {r.finishedAt && " · " + formatShortDateTime(r.finishedAt)}
            </small>
          </span>
        ) : (
          <span className="gname">
            <i className="ic">
              <Icon name={group === "type" ? "layers" : "projects"} size={16} />
            </i>
            {label}
          </span>
        )}
        <Cell label={check ? "Outcome" : "Checks"}>
          {check ? (
            <span
              className={
                "pill " +
                (r.state === "completed"
                  ? "green"
                  : r.state === "failed"
                    ? "red"
                    : "gray")
              }
            >
              <i />
              {r.state}
            </span>
          ) : (
            nf(t.checks)
          )}
        </Cell>
        <Cell label="LLM spend">
          <b>
            {formatUSD(t.amount)}
            {!complete(t) && t.amount !== null ? "*" : ""}
          </b>
        </Cell>
        <Cell label="Cost / check">{average(t, t.checks)}</Cell>
        <Cell label="Confirmed">{nf(t.confirmed)}</Cell>
        <Cell label="Cost / confirmed">
          <b>{average(t, t.confirmed)}</b>
        </Cell>
        <Cell label="Reviewed">
          <span className="progress">
            <i>
              <em style={{ width: all ? coverage : "0" }} />
            </i>
            {coverage}
          </span>
        </Cell>
        <Icon name="chevron-right" size={14} />
      </button>
      {check && open && (
        <div className="moreinfo">
          <b>
            {label} · {r.projectName}
          </b>
          <span>
            {nf(t.reviewed)} reviewed · {nf(t.review)} need review ·{" "}
            {nf(t.evidence)} need evidence ·{" "}
            {complete(t)
              ? "Fully priced"
              : t.partial
                ? "Partial spend"
                : "No price"}
          </span>
          <div>
            <small>{r.key}</small>
            <ContextLink
              className="go"
              to={"/checks?check=" + encodeURIComponent(r.key)}
              returnLabel="Check efficiency"
            >
              Open check <Icon name="arrow-right" size={14} />
            </ContextLink>
          </div>
        </div>
      )}
    </>
  );
}

export function EfficiencyDashboard() {
  const api = usePublicAPI(),
    f = useDashboardFilters();
  const param = f.params.get("group") ?? "";
  const group = Object.hasOwn(groups, param) ? (param as Group) : "type",
    check = group === "check";
  const orders = {
    ...sorts,
    ...(check ? { latest: "Latest" } : { count: "Checks" }),
  };
  const order = Object.hasOwn(orders, f.params.get("order") ?? "")
    ? (f.params.get("order") as keyof typeof orders)
    : "spend";
  const facet = check
      ? facets.find((x) => x === f.params.get("facet"))
      : undefined,
    value = f.params.get("value") ?? "";
  const query: EfficiencyQuery = {
    ...f.common,
    group,
    order,
    ...(facet ? { facet } : {}),
    ...(facet && value ? { value } : {}),
  };
  const result = useQuery({
    queryKey: queryKeys.crossProject.analytics(
      "efficiency",
      f.days,
      f.projectId,
      query,
    ),
    queryFn: ({ signal }) => getEfficiency(api, query, signal),
    ...dashboardPolling(f.pages.cursor),
    retry: false,
    placeholderData: f.placeholderData,
  });
  const d = result.data;
  const drill: Drill = (facet, value = "", order = "spend") =>
    f.update({ group: "check", order, facet: facet ?? "", value }, true);
  const selection =
    facet === "project"
      ? (d?.projects.find((p) => p.projectId === value)?.name ?? value)
      : facet === "type"
        ? auditPresetLabel(value)
        : facet
          ? labels[facet]
          : "";
  return (
    <Dashboard filters={f} result={result}>
      {d &&
        (d.current.checks === 0 ? (
          <section className="panel blank">
            <Icon name="calendar" size={28} />
            <h3>No finished checks</h3>
            <p>
              No checks finished during this period. Try another project or
              period.
            </p>
            {f.days === 7 && (
              <button className="go" onClick={() => f.filter("days", "30")}>
                Last 30 days
              </button>
            )}
          </section>
        ) : (
          <>
            <EfficiencySummary data={d} filters={f} drill={drill} />
            <EfficiencyCharts data={d} filters={f} drill={drill} />
            <Breakdown
              filters={f}
              result={result}
              title="Efficiency breakdown"
              tabs={
                <Tabs
                  name="Efficiency breakdown"
                  options={Object.values(groups)}
                  active={groups[group]}
                  select={(s) =>
                    f.update(
                      {
                        group:
                          Object.keys(groups).find(
                            (k) => groups[k as Group] === s,
                          ) ?? "type",
                        order: "",
                        facet: "",
                        value: "",
                      },
                      true,
                    )
                  }
                />
              }
              order={order}
              orders={orders}
              selection={selection}
              reset={() => drill()}
              summary={
                nf(d.selected) +
                " " +
                (d.selected === 1
                  ? groups[group].slice(0, -1)
                  : groups[group]
                ).toLowerCase() +
                (check
                  ? ""
                  : " · " +
                    nf(d.current.checks) +
                    (d.current.checks === 1 ? " check" : " checks"))
              }
              columns={[
                groups[group].slice(0, -1),
                check ? "Outcome" : "Checks",
                "LLM spend",
                "Cost / check",
                "Confirmed",
                "Cost / confirmed",
                "Reviewed",
                "",
              ]}
              rowClass="costrow"
            >
              {d.items.map((r) => (
                <DetailRow
                  key={group + r.key}
                  row={r}
                  drill={drill}
                  group={group}
                />
              ))}
            </Breakdown>
            <div className="method">
              Each confirmation counts once, on its first check. A dash means
              the metric is unavailable.
              {!complete(d.current) && " * Known subtotal only."}
            </div>
          </>
        ))}
    </Dashboard>
  );
}
