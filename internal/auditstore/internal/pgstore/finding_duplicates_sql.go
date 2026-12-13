package pgstore

// duplicateReviewInputsSQL reads at most 64 explicitly selected first receipts.
// Large prose, subjects and coordinates are excluded or excerpted in PostgreSQL
// before transfer. Oversized coordinates stay available on the original Finding.
const duplicateReviewInputsSQL = `SELECT finding.finding_id, finding.revision,
 jsonb_build_object('findingId',finding.finding_id,'revision',finding.revision,
 'title',left(receipt.report_projection::jsonb->>'title',256),
 'description',left(receipt.report_projection::jsonb->>'description',1024),
 'truncated',length(receipt.report_projection::jsonb->>'title')>256 OR
 length(receipt.report_projection::jsonb->>'description')>1024 OR
 octet_length(coalesce(receipt.report_projection::jsonb->'subject','null'::jsonb)::text)>2048 OR
 octet_length(coalesce(receipt.report_projection::jsonb->'locations','[]'::jsonb)::text)>4096 OR
 jsonb_array_length(coalesce(receipt.report_projection::jsonb->'locations','[]'::jsonb))>32 OR
 octet_length((receipt.report_projection::jsonb->'standard_refs')::text)>4096 OR
 jsonb_array_length(receipt.report_projection::jsonb->'standard_refs')>32,
 'standardRefs',CASE WHEN octet_length((receipt.report_projection::jsonb->'standard_refs')::text)<=4096
 AND jsonb_array_length(receipt.report_projection::jsonb->'standard_refs')<=32
 THEN receipt.report_projection::jsonb->'standard_refs' ELSE 'null'::jsonb END,
 'subject',CASE WHEN octet_length(coalesce(receipt.report_projection::jsonb->'subject','null'::jsonb)::text)<=2048
 THEN coalesce(receipt.report_projection::jsonb->'subject','null'::jsonb) ELSE 'null'::jsonb END,
 'locations',CASE WHEN octet_length(coalesce(receipt.report_projection::jsonb->'locations','[]'::jsonb)::text)<=4096
 AND jsonb_array_length(coalesce(receipt.report_projection::jsonb->'locations','[]'::jsonb))<=32
 THEN coalesce(receipt.report_projection::jsonb->'locations','[]'::jsonb) ELSE '[]'::jsonb END)
 FROM project_findings AS finding
 JOIN projects AS project USING(project_id)
 JOIN finding_proposal_receipts AS receipt ON receipt.receipt_id=finding.first_receipt_id
 WHERE project.owner_id=$1 AND project.project_id=$2 AND project.kind='project'
 AND project.lifecycle_state='active' AND finding.finding_id=ANY($3::text[])
 AND finding.duplicate_target_id IS NULL ORDER BY finding.finding_id COLLATE "C"`
