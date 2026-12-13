import { useEffect, useState } from "react";
import {
  useLocation,
  useNavigate,
  useParams,
  useSearchParams,
} from "react-router";
import { usePublicAPI } from "../../api/context";
import { useAllReports, useProjectsIndex } from "../../api/cross-project";
import { useDocumentTitle } from "../../app/document-title";
import { PaneLayout } from "../../ui";
import { auditProfileLabel } from "../../modules/checks/labels";
import { useReportCheck } from "../../modules/checks/reports";
import { NoReportSelected, ReportDetail } from "./detail";
import { filterSearch, readFilters, type ReportFilters } from "./filters";
import { ReportsList } from "./list";
import { Overview } from "./overview";
import { periodFor } from "./summary";
import "./reports.css";

export function ReportsRoute() {
  const api = usePublicAPI();
  const { auditId } = useParams();
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const { state } = useLocation();
  const filters = readFilters(params);
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    if (!filters.days) return;
    const timer = window.setInterval(() => setNow(new Date()), 60000);
    return () => window.clearInterval(timer);
  }, [filters.days]);
  const period = periodFor(now, filters.days);
  const reports = useAllReports({
    projectId: filters.project,
    page: filters.page,
    since: period.since,
  });
  const { projects } = useProjectsIndex();
  const project =
    projects.find((p) => p.projectId === filters.project)?.name ??
    filters.project;
  const check = useReportCheck(api, auditId);
  const outsideProject =
    filters.project !== null &&
    check.data !== undefined &&
    check.data.projectId !== filters.project;
  const selectedId = outsideProject ? undefined : auditId;
  const list = state?.reportsList === true && !selectedId;
  const back = "/reports" + filterSearch(filters);
  function change(
    update: Partial<ReportFilters>,
    showList = false,
    replace = false,
  ) {
    const next = { ...filters, ...update };
    if (update.days !== undefined || update.project !== undefined) {
      next.page = 0;
      next.search = "";
      next.metric = null;
    }
    if (update.page !== undefined) next.metric = null;
    void navigate("/reports" + filterSearch(next), {
      state: { reportsList: showList },
      preventScrollReset: true,
      replace,
    });
  }
  useDocumentTitle(
    selectedId === undefined || check.data === undefined
      ? "Reports"
      : auditProfileLabel(check.data) + " report",
  );
  return (
    <PaneLayout
      className="rp"
      listLabel="Reports"
      detailLabel="Report"
      showDetail={!list && !outsideProject}
      backLink={
        selectedId && !check.data
          ? { to: back, label: "Back to reports", state: { reportsList: true } }
          : undefined
      }
      list={
        <ReportsList
          selectedId={selectedId}
          filters={filters}
          reports={reports}
          projects={projects}
          change={change}
        />
      }
      detail={
        outsideProject ? (
          <NoReportSelected />
        ) : selectedId === undefined ? (
          <Overview
            key={[filters.project, period.title, reports.page.index].join("/")}
            filters={filters}
            reports={reports}
            period={period.title}
            project={project}
            change={change}
          />
        ) : (
          <ReportDetail
            key={selectedId}
            auditId={selectedId}
            check={check}
            back={back}
          />
        )
      }
    />
  );
}
