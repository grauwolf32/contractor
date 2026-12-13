import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { Link } from "react-router";

import { AUDIT_ID_PATTERN, type Audit } from "../../api/audits";
import { usePublicAPI } from "../../api/context";
import { PublicAPIError } from "../../api/error";
import { getProject } from "../../api/projects";
import { queryKeys } from "../../api/query-keys";
import { ErrorNotice } from "../../app/error-notice";
import { RecordedTime } from "../../app/recorded-time";
import { ButtonLink, DetailPane, EmptyState, IdChip } from "../../ui";
import { auditProfileLabel } from "../../modules/checks/labels";
import { useCheckOutcome } from "../../modules/checks/outcome";
import { CheckOutcome } from "../../widgets/check-outcome/view";
import { useAuditReport } from "../../modules/checks/reports";
import {
  ReportDownloads,
  ReportContent,
  ReportStatusChip,
} from "../../widgets/audit-report/view";

import { Icon } from "../../app/icon";
import { useReportStart } from "./reading-position";
import { useProjections } from "./projections";
import { BriefButton } from "./brief";
import { Ratings } from "./ratings";
import { categories, dateOf, notice, totals, count } from "./summary";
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

function LoadedReport({ audit, back }: { audit: Audit; back: string }) {
  const api = usePublicAPI();
  const body = useReportStart();
  const query = useAuditReport(audit, api);
  const { outcome } = useCheckOutcome(audit);
  const work = sectionPath(audit.projectId, audit.auditId, "work");
  const project = useQuery({
    queryKey: queryKeys.projects.detail(audit.projectId),
    queryFn: () => getProject(api, audit.projectId),
  });
  const ready = query.data?.status === "ready";
  const { rows, retry } = useProjections(
    ready
      ? [{ audit, project: project.data ?? { name: audit.projectId } }]
      : [],
    outcome,
  );
  const row = rows[0];
  const t = totals(rows);
  const type = auditProfileLabel(audit);
  const objective = audit.scope.objective?.trim();
  return (
    <div ref={body} className="rp-body rp-reader">
      <header className="rp-flex">
        <div className="rp-flex rp-return">
          <Link
            className="rp-text rp-mobile"
            aria-label="Back to reports"
            to={back}
            state={{ reportsList: true }}
          >
            <Icon name="list" size={16} />
            Report list
          </Link>
          <Link className="rp-text" to={back}>
            <Icon name="arrow-left" size={16} />
            Overview
          </Link>
        </div>
        {row && query.data && (
          <div className="rp-acts">
            <ReportDownloads
              compact
              auditId={audit.auditId}
              report={query.data}
            />
            <BriefButton
              reports={rows}
              scope={row.name + " · " + dateOf(row, true)}
              warning={query.isError ? "The last report refresh failed." : ""}
            />
          </div>
        )}
      </header>
      <article>
        <div className="rp-reader-title">
          <div className="rp-sub">
            {query.data && <ReportStatusChip status={query.data.status} />}
            <Link to={"/projects/" + encodeURIComponent(audit.projectId)}>
              {project.data?.name ?? "Project"}
            </Link>
            · <RecordedTime value={audit.finishedAt ?? audit.updatedAt} />
          </div>
          {objective && <h1>{objective}</h1>}
          <div className="rp-flex">
            {objective ? (
              <h2 className="rp-source">{type}</h2>
            ) : (
              <h1>{type}</h1>
            )}
            <span className="reports-meta-id">
              Check ID <IdChip value={audit.auditId} label="check ID" />
            </span>
            <ButtonLink
              size="sm"
              to={checkPath(audit.projectId, audit.auditId)}
            >
              Open check
            </ButtonLink>
          </div>
        </div>
        <ReportContent
          review={
            row && (
              <>
                {notice(t) && (
                  <div className="rp-warn" role="status">
                    <span>{notice(t)}</span>
                    <button
                      className="rp-btn"
                      onClick={() => {
                        retry();
                        if (row.gaps === undefined) outcome.retry();
                      }}
                    >
                      Retry totals
                    </button>
                  </div>
                )}
                <div className="rp-counts">
                  {categories.slice(1).map((c) => (
                    <div key={c.id}>
                      <small>{c.title}</small>
                      <b>{count(c.id === "all" ? t.all : t[c.id], t, c.id)}</b>
                    </div>
                  ))}
                </div>
                <Ratings t={t} />
              </>
            )
          }
          audit={audit}
          query={query}
          links={{
            taskResults: checkPath(audit.projectId, audit.auditId),
            coverageGaps: work + "?work=gap",
          }}
        />
      </article>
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
    </div>
  );
}

/**
 * /reports/:auditId: the check's retained report with its header and downloads.
 * `check` is the check's read (useReportCheck), shared with the page title.
 */
export function ReportDetail({
  back,
  auditId,
  check,
}: {
  auditId: string;
  check: UseQueryResult<Audit>;
  back: string;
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
  return <LoadedReport audit={check.data} back={back} />;
}
