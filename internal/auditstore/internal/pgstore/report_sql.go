package pgstore

// reportReadySQL repeats drain checks at the publication boundary. Partial
// snapshot windows in the controller cannot authorize an incomplete report.
const reportReadySQL = `SELECT dispatch_state='closed' AND hold_state<>'held'
 AND outstanding_run_count=0
 AND NOT EXISTS(SELECT 1 FROM audit_tasks WHERE audit_id=$1 AND state IN ('ready','selected'))
 AND NOT EXISTS(SELECT 1 FROM audit_executions WHERE audit_id=$1 AND state IN ` + uncollectedExecutionStatesSQL + `)
 FROM audits WHERE audit_id=$1`

// reportFindingCandidatesSQL bounds candidate count before hydrating first
// receipts. The budget includes canonical fields, the exact projection and
// retained evidence descriptors.
// Return an oversized first entry alone so the caller can fail permanently.
const reportFindingCandidatesSQL = `
WITH candidates AS MATERIALIZED (
 SELECT membership.finding_id
 FROM project_finding_audits AS membership
 WHERE membership.audit_id=$1 AND membership.finding_id>$2
 ORDER BY membership.finding_id LIMIT 200
), sized AS MATERIALIZED (
 SELECT finding.finding_id,octet_length(to_jsonb(finding)::text)
       +coalesce(octet_length(receipt.report_projection::text),0)
       +coalesce(octet_length(receipt.project_evidence::text),0)+1024 AS bytes
 FROM candidates JOIN project_findings AS finding USING(finding_id)
 LEFT JOIN finding_proposal_receipts AS receipt ON receipt.receipt_id=finding.first_receipt_id
), bounded AS (
 SELECT *,sum(bytes) OVER (ORDER BY finding_id) AS used,
 row_number() OVER (ORDER BY finding_id) AS ordinal FROM sized
)
SELECT ` + qualifiedProjectFindingColumns + `,receipt.report_projection,receipt.project_evidence
 FROM bounded JOIN project_findings AS finding USING(finding_id)
 LEFT JOIN finding_proposal_receipts AS receipt ON receipt.receipt_id=finding.first_receipt_id
 WHERE used <= 8388608 OR ordinal=1 ORDER BY finding.finding_id`

// reportExecutionsSQL reads only the retained attempt provenance; collection
// payloads are represented by exact source/result descriptors on the Tasks.
const reportExecutionsSQL = `
SELECT execution_id, jsonb_build_object(
 'executionId',execution_id,'runId',run_id,
 'workflowRole',workflow_role,'terminalOutcome',terminal_outcome,
 'receiptId',collection_receipt_id,'disposition',collection_disposition,
 'sourceOutput',collection_source_output_ref,'sourceDigest',collection_source_output_digest,
 'provenance',run_provenance)
 FROM audit_executions WHERE audit_id=$1 AND execution_id>$2
 ORDER BY execution_id LIMIT 200`

// auditDocumentLinkSQL pins one part inside the encompassing group transaction.
const auditDocumentLinkSQL = `INSERT INTO audit_artifact_links
 (audit_id,artifact_scope,logical_key,artifact_ref,artifact_digest,media_type,size_bytes,source_provenance)
 VALUES ($1,'audit',$2,$3::jsonb,$4,$5,$6,$7::jsonb)`

// A locked Audit serializes writers. A replay of this key must agree on every
// byte, including the original encoding. Neither path updates the stored page.
const saveReportPageSQL = `
WITH inserted AS (
 INSERT INTO audit_report_pages(audit_id, audit_revision, project_revision, ordinal, payload, size_bytes, sha256)
 VALUES ($1, $2, $3, $4, $5, octet_length($5::bytea), sha256($5::bytea))
 ON CONFLICT DO NOTHING RETURNING true
)
SELECT EXISTS (SELECT FROM inserted) OR EXISTS (
 SELECT FROM audit_report_pages
 WHERE audit_id=$1 AND audit_revision=$2 AND project_revision=$3 AND ordinal=$4
   AND payload=$5 AND size_bytes=octet_length($5::bytea) AND sha256=sha256($5::bytea)
)`

// Read in primary-key order, one bounded batch at a time. The final batch
// includes room to detect a trailing row beyond the committed cursor.
const reportPageBatchSQL = `
SELECT ordinal, payload, size_bytes, sha256 FROM audit_report_pages
 WHERE audit_id=$1 AND audit_revision=$2 AND project_revision=$3 AND ordinal >= $4
 ORDER BY ordinal LIMIT $5`
