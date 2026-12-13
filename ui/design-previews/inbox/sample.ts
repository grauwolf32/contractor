export const projects = {
  shop: "Checkout",
  billing: "Billing",
  accounts: "Customer accounts",
  delivery: "Delivery",
};
export type Project = keyof typeof projects;
export type Rating = "critical" | "high" | "medium" | "low" | "";
export type Group = "decide" | "unblock" | "ready" | "running";
export type Entry = {
  key: string;
  project: Project;
  title: string;
  hours: number;
  note: string;
} & (
  | { group: "decide"; rating: Rating }
  | { group: "ready"; state: "completed" }
  | { group: "running"; state: "active"; progress: number }
  | { group: "unblock"; state: "paused" | "failed" }
);

function review(
  id: string,
  project: Project,
  rating: Rating,
  hours: number,
  title: string,
  note: string,
): Entry {
  return {
    key: "issue:project_" + project + ":finding_" + id,
    group: "decide",
    project,
    title,
    rating,
    hours,
    note,
  };
}

const reviews = [
  review(
    "locale",
    "delivery",
    "low",
    2,
    "Delivery dates use different time zones",
    "The receipt and the dispatch summary show different dates for the same delivery.",
  ),
  review(
    "invoice",
    "billing",
    "high",
    5,
    "Invoice total differs from the payment receipt",
    "The two saved totals disagree after the discount was applied. Compare the receipt and invoice before classifying this difference.",
  ),
  review(
    "email",
    "accounts",
    "medium",
    11,
    "Email preferences were reset after a profile update",
    "The original preference was missing in the saved profile summary.",
  ),
  review(
    "credits",
    "billing",
    "critical",
    29,
    "Refunds may be counted twice in the ledger",
    "Two ledger entries refer to one refund in the monthly statement. Review the settlement record to determine whether both entries are final.",
  ),
  review(
    "delivery",
    "delivery",
    "medium",
    44,
    "Dispatch events appear out of order",
    "The dispatch record was filed before the order appeared as ready.",
  ),
  review(
    "expiry",
    "shop",
    "",
    55,
    "Voucher expiry is missing from the order summary",
    "The order summary has no expiry date for a time-limited voucher.",
  ),
  review(
    "cart",
    "shop",
    "high",
    74,
    "Order total changes after confirmation",
    "The final receipt and order confirmation show different amounts.",
  ),
  review(
    "rounding",
    "billing",
    "low",
    111,
    "Regional tax amounts round differently",
    "The invoice rounds individual amounts while the summary rounds the total.",
  ),
  review(
    "export",
    "accounts",
    "high",
    192,
    "Archived profiles still appear in customer exports",
    "The monthly customer export contains records already marked as archived. The export date needs to be checked against the archive dates.",
  ),
  review(
    "payment",
    "shop",
    "critical",
    216,
    "A single order may be charged twice",
    "Two payment records share an order number. One may be a temporary hold. Check the settlement status before confirming a duplicate charge.",
  ),
  review(
    "address",
    "accounts",
    "medium",
    288,
    "Address changes are missing from the activity log",
    "The latest address differs from the recorded history.",
  ),
  review(
    "cancel",
    "shop",
    "medium",
    336,
    "Cancelled orders still appear in daily totals",
    "The daily sales summary includes an order marked as cancelled.",
  ),
];

const checks: Entry[] = [
  {
    key: "check:audit_sync",
    project: "billing",
    group: "unblock",
    state: "paused",
    hours: 2,
    title: "Payment reconciliation",
    note: "The check reached its time limit.",
  },
  {
    key: "check:audit_ship",
    project: "delivery",
    group: "unblock",
    state: "failed",
    hours: 6,
    title: "Delivery status review",
    note: "The source file was unavailable.",
  },
  {
    key: "report:audit_price",
    project: "shop",
    group: "ready",
    state: "completed",
    hours: 1,
    title: "Order totals and discounts",
    note: "The review covered cart totals, vouchers and receipts. The team should compare the final receipt with the order confirmation.",
  },
  {
    key: "report:audit_month",
    project: "billing",
    group: "ready",
    state: "completed",
    hours: 5,
    title: "Monthly invoice reconciliation",
    note: "The review covered invoices and refunds. Some settlement dates still need reconciliation.",
  },
  {
    key: "report:audit_profiles",
    project: "accounts",
    group: "ready",
    state: "completed",
    hours: 27,
    title: "Customer profile changes",
    note: "Profile changes were compared with the export history. Archived records need review.",
  },
  {
    key: "check:audit_orders",
    project: "shop",
    group: "running",
    state: "active",
    hours: 1,
    title: "Order history",
    progress: 7,
    note: "Compare the order history with the activity log.",
  },
  {
    key: "check:audit_returns",
    project: "delivery",
    group: "running",
    state: "active",
    hours: 3,
    title: "Returns and exchanges",
    progress: 3,
    note: "Review the exchange history and return dates.",
  },
];
export const unavailableReport = checks.find(
  (i) => i.key === "report:audit_profiles",
)!;
export function sample(state: string | null): Entry[] {
  return state === "empty"
    ? []
    : state === "clear"
      ? checks
      : [...reviews, ...checks];
}
