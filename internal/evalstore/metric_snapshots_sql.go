package evalstore

// Read one stored record per Stage in the owned Runs, with one extra row
// to detect truncation. Validate each original before discarding detail.
// The caller bounds the compact projection, not the expanded jsonb text.
const metricSnapshotsQuery = `
SELECT stage.run_id, stage.stage_execution_id, metrics.metrics,
    stage.planner_started_at IS NOT NULL,
    (SELECT count(*) FROM stage_allocations allocation
        WHERE allocation.stage_execution_id = stage.stage_execution_id)::int
FROM stage_executions stage
JOIN workflow_runs run USING (run_id)
LEFT JOIN stage_metrics metrics USING (stage_execution_id)
WHERE stage.run_id = ANY($1) AND run.owner_id = $2
ORDER BY stage.run_id, stage.stage_execution_id
LIMIT $3
`
