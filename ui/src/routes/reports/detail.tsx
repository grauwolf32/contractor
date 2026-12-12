import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { Link } from "react-router";

import { AUDIT_ID_PATTERN, type Audit } from "../../api/audits";
import { usePublicAPI } from "../../api/context";
import { PublicAPIError } from "../../api/error";
import { getProject } from "../../api/projects";
import { queryKeys } from "../../api/query-keys";
import { ErrorNotice } from "../../app/error-notice";
import { RecordedTime } from "../../app/recorded-time";
import {
  ButtonLink,
  DetailHeader,
  DetailPane,
  EmptyState,
  IdChip,
} from "../../ui";
import { auditProfileLabel } from "../../modules/checks/labels";
import { useCheckOutcome } from "../../modules/checks/outcome";
import { CheckOutcome } from "../../widgets/check-outcome/view";
import { useAuditReport } from "../../modules/checks/reports";
import {
  ReportContent,
  ReportStatusChip,
} from "../../widgets/audit-report/view";

import "./reports.css";
import { checkPath, sectionPath } from "../../modules/checks/links";

/** The detail pane when no report is selected. */
export function NoReportSelected() {
  return (
    <DetailPane>
      <EmptyState title="Choose a report">
        <p>Pick a report to read its summary or download it.</p>
      </EmptyState>
    </DetailPane>
  );
}

function LoadedReport({ audit }: { audit: Audit }) {
  const api = usePublicAPI();
  const query = useAuditReport(audit, api);
  const { outcome } = useCheckOutcome(audit);
  const work = sectionPath(audit.projectId, audit.auditId, "work");
  const project = useQuery({
    queryKey: queryKeys.projects.detail(audit.projectId),
    queryFn: () => getProject(api, audit.projectId),
  });
  return (
    <DetailPane
      header={
        <DetailHeader
          title={auditProfileLabel(audit)}
          status={
            query.data === undefined ? undefined : (
              <ReportStatusChip status={query.data.status} />
            )
          }
          meta={
            <>
              <Link to={`/projects/${encodeURIComponent(audit.projectId)}`}>
                {project.data?.name ?? "Project"}
              </Link>
              <span className="reports-meta-id">
                Check ID <IdChip value={audit.auditId} label="check ID" />
              </span>
              <span>
                Updated <RecordedTime value={audit.updatedAt} />
              </span>
            </>
          }
          actions={
            <ButtonLink
              size="sm"
              to={checkPath(audit.projectId, audit.auditId)}
            >
              Open check
            </ButtonLink>
          }
        />
      }
    >
      <CheckOutcome
        {...outcome}
        key={audit.auditId}
        context="report"
        project={project.data?.name}
        report={query.isError ? undefined : query.data?.status}
        links={{
          review: sectionPath(audit.projectId, audit.auditId, "findings"),
          work,
          gaps: work + "?work=gap",
        }}
      />
      <ReportContent
        audit={audit}
        query={query}
        links={{
          taskResults: checkPath(audit.projectId, audit.auditId),
          coverageGaps: work + "?work=gap",
        }}
      />
    </DetailPane>
  );
}

/**
 * /reports/:auditId: the check's retained report with its header and downloads.
 * `check` is the check's read (useReportCheck), shared with the page title.
 */
export function ReportDetail({
  auditId,
  check,
}: {
  auditId: string;
  check: UseQueryResult<Audit>;
}) {
  if (!AUDIT_ID_PATTERN.test(auditId))
    return (
      <DetailPane>
        <EmptyState title="This report link is not valid">
          <p>Choose a report from the list.</p>
        </EmptyState>
      </DetailPane>
    );
  if (check.data === undefined) {
    if (check.error === null)
      return (
        <DetailPane>
          <p className="ui-caption" role="status">
            Loading the report…
          </p>
        </DetailPane>
      );
    if (check.error instanceof PublicAPIError && check.error.status === 404)
      return (
        <DetailPane>
          <EmptyState title="This check is not available">
            <p>It may have been deleted, or it is not yours to read.</p>
          </EmptyState>
        </DetailPane>
      );
    return (
      <DetailPane>
        <ErrorNotice
          error={check.error}
          context="Could not load the check"
          onRetry={() => void check.refetch()}
          retryPending={check.isFetching}
        />
      </DetailPane>
    );
  }
  return <LoadedReport audit={check.data} />;
}
