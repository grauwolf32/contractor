export const projects = [
  ["checkout", "Checkout", "coins"],
  ["billing", "Billing", "reports"],
  ["accounts", "Customer accounts", "user"],
  ["catalog", "Product catalog", "catalog"],
  ["orders", "Order management", "checklist"],
  ["shipping", "Delivery", "workflow"],
] as const;
export type ProjectKey = (typeof projects)[number][0];
export type Category = "all" | "pending" | "confirmed" | "gaps";
export type State = "normal" | "partial" | "empty";
export const levels = ["Critical", "High", "Medium", "Low"] as const;
type Level = (typeof levels)[number];
export interface Report {
  id: string;
  project: ProjectKey;
  name: string;
  days: number;
  summary: string;
  pending: number;
  confirmed: Level[];
  gaps: string[];
  missing?: boolean;
}
export function label(id: ProjectKey) {
  return projects.find((p) => p[0] === id)![1];
}
export function dateOf(row: Report) {
  return new Date(Date.UTC(2026, 11, 13 - row.days, 10, 0)).toLocaleDateString(
    "en-GB",
    { day: "numeric", month: "short", timeZone: "UTC" },
  );
}
// Separate sample observations for every report. No issue is shared by two reports.
const rows: Report[] = [
  {
    id: "payments",
    project: "checkout",
    name: "Payment reconciliation",
    days: 0,
    pending: 4,
    confirmed: ["High", "Medium"],
    gaps: ["The sample excludes payments settled in a second currency."],
    summary:
      "Two payment totals differ from the ledger. Four entries still need a decision from the finance team.",
  },
  {
    id: "credits",
    project: "billing",
    name: "Credit notes and refunds",
    days: 1,
    pending: 3,
    confirmed: ["High"],
    gaps: [],
    summary:
      "One credit note uses the original tax amount after a partial refund. Three additional notes await review.",
  },
  {
    id: "preferences",
    project: "accounts",
    name: "Communication preferences",
    days: 2,
    pending: 2,
    confirmed: ["Medium"],
    gaps: ["The export excludes customers who joined before July."],
    summary:
      "The exported language differs from the saved preference in one account. Two more records are waiting for review.",
  },
  {
    id: "catalog",
    project: "catalog",
    name: "Regional price consistency",
    days: 3,
    pending: 0,
    confirmed: ["Low"],
    gaps: [],
    summary:
      "The regional list uses an outdated currency label. All observations in this report have a recorded decision.",
  },
  {
    id: "fulfillment",
    project: "orders",
    name: "Order status history",
    days: 4,
    pending: 1,
    confirmed: [],
    gaps: ["Archived orders from the previous quarter were unavailable."],
    summary:
      "One delivery event is missing its date. The operations team still needs to decide whether the record is complete.",
  },
  {
    id: "delivery",
    project: "shipping",
    name: "Delivery window estimates",
    days: 6,
    pending: 0,
    confirmed: [],
    gaps: [],
    summary:
      "The recorded delivery windows matched the dates in the supplied export. No observations await review.",
  },
  {
    id: "cart",
    project: "checkout",
    name: "Cart totals and discounts",
    days: 8,
    pending: 1,
    confirmed: ["High"],
    gaps: [],
    summary:
      "A combined discount changes the final total twice. One further discount entry awaits review.",
  },
  {
    id: "receipts",
    project: "billing",
    name: "Monthly invoice totals",
    days: 10,
    pending: 1,
    confirmed: ["Medium"],
    gaps: [],
    summary:
      "A rounding difference affects the monthly total on one invoice. A second difference needs review.",
  },
  {
    id: "profile",
    project: "accounts",
    name: "Customer profile exports",
    days: 14,
    pending: 0,
    confirmed: ["Low"],
    gaps: [],
    summary:
      "One address label is out of date in the exported file. All observations have an analyst decision.",
  },
  {
    id: "tracking",
    project: "shipping",
    name: "Shipment tracking history",
    days: 19,
    pending: 0,
    confirmed: [],
    gaps: [],
    summary:
      "The sample includes all expected delivery milestones. No observations await review.",
  },
];
export function records(state: State): Report[] {
  if (state === "empty") return [];
  return rows.map((row) => ({
    ...row,
    missing: state === "partial" && (row.id === "credits" || row.id === "cart"),
  }));
}
export function totals(reports: Report[]) {
  const known = reports.filter((r) => !r.missing);
  const confirmed = known.flatMap((r) => r.confirmed);
  return {
    all: reports.length,
    projects: new Set(reports.map((r) => r.project)).size,
    missing: reports.length - known.length,
    pending: known.reduce((n, r) => n + r.pending, 0),
    confirmed: confirmed.length,
    severity: levels.map((label) => ({
      label,
      count: confirmed.filter((l) => l === label).length,
    })),
    gaps: known.reduce((n, r) => n + r.gaps.length, 0),
  };
}
export type Totals = ReturnType<typeof totals>;
export function count(n: number, t: Totals) {
  return !t.missing ? String(n) : n ? n + "+" : "—";
}
export function rank(reports: Report[]) {
  return projects
    .map(([key, title, icon]) => {
      const list = reports.filter((r) => r.project === key);
      return { key, title, icon, list, total: totals(list) };
    })
    .filter((p) => p.list.length)
    .sort(
      (a, b) =>
        b.total.pending - a.total.pending ||
        b.total.confirmed - a.total.confirmed ||
        a.list[0]!.days - b.list[0]!.days,
    );
}
export function narrative(reports: Report[]) {
  const t = totals(reports);
  if (!t.all) return "There are no reports in this period.";
  if (t.missing === t.all)
    return "Report summaries are available. Review and coverage counts could not be loaded.";
  const parts = rank(reports);
  const top = parts[0]!;
  const known = reports.filter((r) => !r.missing);
  if (known.length === 1) return known[0]!.summary;
  const high = parts.filter((p) =>
    p.total.severity.slice(0, 2).some((s) => s.count),
  );
  const important = t.severity[0]!.count + t.severity[1]!.count;
  const detail = important
    ? important +
      " confirmed " +
      (important === 1 ? "issue is" : "issues are") +
      " rated High" +
      (t.severity[0]!.count ? " or Critical" : "") +
      "."
    : "";
  const intro = t.missing ? "Among the available results, " : "";
  if (parts.length === 1) {
    const line = t.pending
      ? top.title +
        " has " +
        t.pending +
        " pending decisions across " +
        known.length +
        " reports."
      : "No decisions are pending for " + top.title + ".";
    return [intro + line, detail].join(" ").trim();
  }
  const focus = high.length ? high : [top];
  const names = focus.map((p) => p.title).join(" and ");
  const awaiting = focus.reduce((n, p) => n + p.total.pending, 0);
  const where = names + (focus.length === 1 ? " has " : " have ");
  const open = awaiting + " of " + t.pending + " pending decisions";
  if (important && awaiting)
    return (
      intro +
      where +
      open +
      " and " +
      (important > 1 ? "all " + important : "the only") +
      " confirmed high-severity " +
      (important === 1 ? "issue." : "issues.")
    );
  return (
    intro +
    (t.pending
      ? top.title +
        " has " +
        top.total.pending +
        " of " +
        t.pending +
        " pending decisions."
      : "All reported observations have a decision.")
  );
}
