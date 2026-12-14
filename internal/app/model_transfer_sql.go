package app

// Scan the sparse indexes in primary key order. One page is at most 16 MiB
// of snapshots. NULL signals oversize, preventing accidental large reads.
// jsonb::text includes whitespace absent from the compact Run encoding.
const liveRunModelsSQL = `
 SELECT run_id,''::text,CASE WHEN octet_length(workflow_snapshot::text)<=$3 THEN workflow_snapshot END
 FROM workflow_runs
 WHERE state IN ('initializing','pending','running','waiting','cancelling') AND (run_id,''::text)>($1,$2)
 ORDER BY run_id LIMIT 4`

// A retained draft is executable even if it has no child Run yet.
const liveAuditModelsSQL = `
 SELECT audit_id,''::text,CASE WHEN octet_length(profile_snapshot::text)<=$3 THEN profile_snapshot END
 FROM audits
 WHERE state IN ('draft','active','paused','finalizing','cancelling') AND (audit_id,''::text)>($1,$2)
 ORDER BY audit_id LIMIT 1`

// Only server-owned executable plans can create work from a retained binding.
const liveBindingModelsSQL = `
 SELECT e.experiment_id,r.resource_path,CASE WHEN octet_length(r.document)<=$3 THEN r.document END
 FROM eval_experiments e JOIN eval_plan_resources r USING(experiment_id)
 WHERE e.control_mode='server' AND e.plan_document IS NOT NULL AND e.state NOT IN ('finished','cancelled')
 AND r.resource_path LIKE 'bindings/%'
 AND (e.experiment_id,r.resource_path)>($1,$2)
 ORDER BY e.experiment_id,r.resource_path LIMIT 16`
