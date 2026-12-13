package pgstore

const projectFindingSummaryColumns = `finding.finding_id,finding.project_id,left(finding.title,256),length(finding.title)>256,
finding.subject_kind,finding.subject_key,finding.subject_truncated,finding.severity_suggestion,
finding.state,finding.analyst_verdict,finding.analyst_severity,finding.duplicate_target_id,
finding.revision,finding.created_at,finding.updated_at`

// Limit membership candidates before reading canonical state. Filtering can
// yield an empty progress page; no join may search an entire Audit to fill it.
var listFindingsSQL = `SELECT ` + projectFindingSummaryColumns + `,true
 FROM (
   SELECT membership.* FROM project_finding_audits AS membership
   JOIN audits AS audit USING(audit_id)
   WHERE audit.owner_id=$1 AND membership.audit_id=$2
   AND (membership.finding_created_at,membership.finding_id COLLATE "C")>(coalesce($3::timestamptz,'-infinity'),$4::text COLLATE "C")
   ORDER BY membership.finding_created_at,membership.finding_id COLLATE "C" LIMIT $5
 ) AS membership
 CROSS JOIN LATERAL (SELECT * FROM project_findings AS current
   WHERE current.project_id=membership.project_id AND current.finding_id=membership.finding_id OFFSET 0) AS finding
 ORDER BY membership.finding_created_at,membership.finding_id COLLATE "C"`

const findingPageBasisSQL = `SELECT audit.revision,fence.revision,statement_timestamp()
 FROM audits AS audit JOIN finding_correlation_fences AS fence USING(project_id)
 WHERE audit.owner_id=$1 AND audit.audit_id=$2`

// owner_id is an immutable index scope derived from the Project at creation.
// First bound candidates within this owner; then check Project visibility.
// Deleting/evaluation Projects cannot force a full owner-history scan.
var listOwnerFindingsSQL = `SELECT ` + projectFindingSummaryColumns + `, project.owner_id=$1
 AND project.kind='project' AND project.lifecycle_state='active'
 AND NOT contractor_managed_eval_project(project.owner_id,project.project_id)
 AND EXISTS (SELECT 1 FROM project_finding_sources s
   WHERE s.project_id=finding.project_id AND s.finding_id=finding.finding_id AND s.eval_context IS NULL) AS visible
 FROM (
   SELECT * FROM project_findings WHERE owner_id=$1
   AND (created_at,finding_id COLLATE "C")<(coalesce($2::timestamptz,'infinity'),$3::text COLLATE "C")
   ORDER BY created_at DESC,finding_id COLLATE "C" DESC LIMIT $4
 ) AS finding
 CROSS JOIN LATERAL (SELECT * FROM projects WHERE project_id=finding.project_id OFFSET 0) AS project
 ORDER BY finding.created_at DESC,finding.finding_id COLLATE "C" DESC`

// An experiment compares observations. Page exact sources in owner order
// before applying filters, including when many belong to the same Finding.
// A selected experiment gets a separate index seek even under a generic plan.
// Newer experiments must not consume any rows in the selected window.
var listEvalFindingsSQL = evalFindingWindowSQL("")
var listExperimentFindingsSQL = evalFindingWindowSQL(" AND (eval_context->>'evalId')=($5::jsonb->>'evalId')")

func evalFindingWindowSQL(experiment string) string {
	return `SELECT ` + projectFindingSummaryColumns + `,
 project.owner_id=$1 AND project.kind='project' AND project.lifecycle_state='active'
 AND source.eval_context @> $5::jsonb AS visible,
 source.receipt_id,source.created_at,source.eval_context
 FROM (
   SELECT * FROM project_finding_sources WHERE eval_owner_id=$1` + experiment + `
   AND (created_at,receipt_id COLLATE "C")<(coalesce($2::timestamptz,'infinity'),$3::text COLLATE "C")
   ORDER BY created_at DESC,receipt_id COLLATE "C" DESC LIMIT $4
 ) AS source
 CROSS JOIN LATERAL (SELECT * FROM project_findings AS current
   WHERE current.project_id=source.project_id AND current.finding_id=source.finding_id AND current.owner_id=$1 OFFSET 0) AS finding
 CROSS JOIN LATERAL (SELECT * FROM projects WHERE project_id=finding.project_id OFFSET 0) AS project
 ORDER BY source.created_at DESC,source.receipt_id COLLATE "C" DESC`
}

var listProjectFindingsSQL = `SELECT ` + projectFindingSummaryColumns + `,true
 FROM project_findings AS finding JOIN projects AS project USING(project_id)
 WHERE project.owner_id=$1 AND finding.project_id=$2 AND project.lifecycle_state='active'
 AND (finding.created_at,finding.finding_id COLLATE "C")<(coalesce($3::timestamptz,'infinity'),$4::text COLLATE "C")
 ORDER BY finding.created_at DESC,finding.finding_id COLLATE "C" DESC LIMIT $5`
