import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { dashboardPolling } from "../../app/dashboard-polling";
import {
  getReview,
  type Review,
  type ReviewQuery,
} from "../../api/review-analytics";
import { ContextLink } from "../../app/context-navigation";
import { formatNumber, formatTimestamp } from "../../app/format";
import { Icon } from "../../app/icon";
import { Cell } from "../../ui/analytics";
import { Dashboard, Breakdown, Tabs } from "../../widgets/analytics/dashboard";
import { elapsed, useDashboardFilters } from "../../widgets/analytics/filters";
import { issuePath } from "./links";
import { ReviewSummary, ReviewCharts } from "./review-charts";

type Group = NonNullable<ReviewQuery["group"]>;
const groups: Record<Group, string> = {
  open: "Open",
  incoming: "Incoming",
  decisions: "Decisions",
  all: "All",
  binary: "Confirmed or rejected",
  timed: "Decision time",
  confirmed: "Confirmed",
  rejected: "Rejected",
  duplicate: "Duplicate",
  changed: "Changed severity",
  cell: "AI → Analyst",
  day: "Activity",
  age: "Open age",
  project: "Open project",
  priority: "High or critical",
  cohort: "Pending from finished checks",
  review: "Needs review",
  evidence: "Needs evidence",
};
const orders = {
  oldest: "Oldest",
  newest: "Newest",
  severity: "AI severity",
  latest: "Last decision",
  delay: "Longest wait",
};
const pills: Record<string, [string, string]> = {
  review: ["Needs review", "blue"],
  "needs-evidence": ["Needs evidence", "yellow"],
  confirmed: ["Confirmed", "green"],
  rejected: ["Rejected", "gray"],
  duplicate: ["Duplicate", "violet"],
  critical: ["Critical", "red"],
  high: ["High", "yellow"],
  medium: ["Medium", "blue"],
  low: ["Low", "teal"],
  informational: ["Info", "gray"],
};
function Pill({ value }: { value: string }) {
  const p = pills[value];
  return p ? (
    <span className={"pill " + p[1]}>
      <i />
      {p[0]}
    </span>
  ) : (
    <>—</>
  );
}
function ReviewRow({
  item: r,
  asOf,
}: {
  item: Review["items"][number];
  asOf: string;
}) {
  const [open, setOpen] = useState(false);
  const time = elapsed(
    (Date.parse(r.decidedAt ?? asOf) - Date.parse(r.createdAt)) / 1000,
  );
  return (
    <>
      <button
        className="data-row issrow"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <span className="rname">
          <b>{r.title}</b>
          <small>
            {r.projectName} ·{" "}
            {r.id.length > 18 ? r.id.slice(0, 8) + "…" + r.id.slice(-6) : r.id}
          </small>
        </span>
        <Cell label="AI severity">
          <Pill value={r.suggested} />
        </Cell>
        <Cell label="Analyst">
          <Pill value={r.analyst} />
        </Cell>
        <Cell label="Decision">
          <Pill value={r.state} />
        </Cell>
        <Cell label={r.decidedAt ? "Time to decision" : "Age"}>{time}</Cell>
        <Icon name="chevron-right" size={14} />
      </button>
      {open && (
        <div className="moreinfo">
          <b>{r.title}</b>
          <span>
            Created {formatTimestamp(r.createdAt)}
            {r.decidedAt ? " · Decision " + formatTimestamp(r.decidedAt) : ""}
          </span>
          <div>
            <small>{r.id}</small>
            <ContextLink
              className="go"
              to={issuePath(r.projectId, r.id) + "?state=all"}
              returnLabel="Review analytics"
            >
              Open issue <Icon name="arrow-right" size={14} />
            </ContextLink>
          </div>
        </div>
      )}
    </>
  );
}
export function ReviewDashboard() {
  const api = usePublicAPI();
  const f = useDashboardFilters();
  const param = f.params.get("group") ?? "";
  const group = Object.hasOwn(groups, param) ? (param as Group) : "open";
  const decided = [
    "decisions",
    "binary",
    "confirmed",
    "rejected",
    "duplicate",
    "timed",
    "cell",
    "changed",
  ].includes(group);
  const order = Object.hasOwn(orders, f.params.get("order") ?? "")
    ? (f.params.get("order") as keyof typeof orders)
    : decided
      ? "latest"
      : "oldest";
  const value = f.params.get("value") ?? "";
  const query: ReviewQuery = {
    ...f.common,
    group,
    order,
    ...(value ? { value } : {}),
  };
  const result = useQuery({
    queryKey: queryKeys.crossProject.analytics(
      "review",
      f.days,
      f.projectId,
      query,
    ),
    queryFn: ({ signal }) => getReview(api, query, signal),
    ...dashboardPolling(f.pages.cursor),
    retry: false,
    placeholderData: f.placeholderData,
  });
  const d = result.data;
  const drill = (g: Group, v = "") =>
    f.update(
      {
        group: g,
        value: v,
        order: g === "timed" ? "delay" : g === "incoming" ? "newest" : "",
      },
      true,
    );
  const options = ["Open", "Incoming", "Decisions", "All"] as const;
  const tab = decided
    ? "Decisions"
    : group === "day"
      ? "All"
      : group === "all" || group === "incoming"
        ? groups[group]
        : "Open";
  const label =
    group === "project"
      ? d?.backlog.find((x) => x.key === value)?.name
      : group === "age"
        ? (
            {
              day: "Under 24h",
              three: "1–3 days",
              week: "3–7 days",
              two: "7–14 days",
              older: "14+ days",
            } as Record<string, string>
          )[value]
        : value.replace(":", " → ");
  const selection =
    groups[group] === tab
      ? ""
      : groups[group] + (value ? " · " + (label ?? value) : "");
  return (
    <Dashboard review filters={f} result={result}>
      {d && (
        <>
          <ReviewSummary
            data={d}
            drill={drill}
            pinned={!!f.pages.cursor}
            failed={result.isError}
          />
          <ReviewCharts data={d} drill={drill} />
          <Breakdown
            filters={f}
            result={result}
            title="Issue details"
            tabs={
              <Tabs
                name="Issue details"
                options={options}
                active={tab}
                select={(s) => drill(s.toLowerCase() as Group)}
              />
            }
            order={order}
            orders={
              decided
                ? orders
                : {
                    oldest: "Oldest",
                    newest: "Newest",
                    severity: "AI severity",
                  }
            }
            selection={selection}
            reset={() => drill(tab.toLowerCase() as Group)}
            summary={
              formatNumber(d.selected) +
              (d.selected === 1 ? " issue" : " issues")
            }
            columns={[
              "Issue",
              "AI severity",
              "Analyst",
              "Decision",
              "Age / time to decision",
              "",
            ]}
            rowClass="issrow"
          >
            {d.items.map((r) => (
              <ReviewRow key={r.id} item={r} asOf={d.asOf} />
            ))}
          </Breakdown>
        </>
      )}
    </Dashboard>
  );
}
