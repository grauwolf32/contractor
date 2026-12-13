import { PROJECT_ID_PATTERN } from "../../api/projects";

/**
 * The list filter of /reports: ready reports. Pending and unavailable report
 * statuses stay on their checks and are readable at /reports/:auditId.
 */
type ReportFilter = "ready" | "all";

export interface ReportFilters {
  status: ReportFilter;
  /** Only reports of this project; null for every project. */
  project: string | null;
  page: number;
  days: 7 | 30 | null;
  metric: "pending" | "confirmed" | "gaps" | null;
  sort: "confirmed" | "latest" | "name" | "gaps" | null;
  search: string;
}

/** URL parameters of the list; the selected report is the path. */
const STATUS_PARAM = "status";
const PROJECT_PARAM = "project";
const PAGE_PARAM = "page";

const STATUS_FILTERS: readonly ReportFilter[] = ["ready", "all"];

function isReportFilter(value: string | null): value is ReportFilter {
  return STATUS_FILTERS.some((filter) => filter === value);
}

/**
 * Reads `?status=ready|all&project=<projectId>`. A missing or
 * unknown status is "all"; an invalid project ID is no project filter.
 */
export function readFilters(params: URLSearchParams): ReportFilters {
  const status = params.get(STATUS_PARAM);
  const project = params.get(PROJECT_PARAM);
  const page = params.get(PAGE_PARAM) ?? "0";
  const days = params.get("days");
  const metric = params.get("metric");
  const sort = params.get("sort");
  return {
    days: days === "7" ? 7 : days === "30" ? 30 : null,
    metric:
      metric === "pending" || metric === "confirmed" || metric === "gaps"
        ? metric
        : null,
    sort:
      sort === "confirmed" ||
      sort === "latest" ||
      sort === "name" ||
      sort === "gaps"
        ? sort
        : null,
    search: (params.get("q") ?? "").slice(0, 160),
    status: isReportFilter(status) ? status : "all",
    project:
      project !== null && PROJECT_ID_PATTERN.test(project) ? project : null,
    page: /^(?:0|[1-9][0-9]{0,5})$/.test(page) ? Number(page) : 0,
  };
}

/** The list's query string for these filters ("" for the defaults). */
export function filterSearch(filters: ReportFilters): string {
  const params = new URLSearchParams();
  if (filters.status !== "all") params.set(STATUS_PARAM, filters.status);
  if (filters.project !== null) params.set(PROJECT_PARAM, filters.project);
  if (filters.page > 0) params.set(PAGE_PARAM, String(filters.page));
  if (filters.days) params.set("days", String(filters.days));
  if (filters.metric) params.set("metric", filters.metric);
  if (filters.sort) params.set("sort", filters.sort);
  if (filters.search) params.set("q", filters.search);
  const search = params.toString();
  return search === "" ? "" : `?${search}`;
}

/** /reports/:auditId with the list's filters, so the list stays as it was. */
export function reportPath(auditId: string, filters: ReportFilters): string {
  return `/reports/${encodeURIComponent(auditId)}${filterSearch(filters)}`;
}

export interface ViewProps {
  reports: ReturnType<typeof import("../../api/cross-project").useAllReports>;
  filters: ReportFilters;
  change: (
    patch: Partial<ReportFilters>,
    showList?: boolean,
    replace?: boolean,
  ) => void;
}
