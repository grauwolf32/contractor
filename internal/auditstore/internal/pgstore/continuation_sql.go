package pgstore

import artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"

// Per-workflow reverse seek avoids rescanning settled history to recover the
// last frozen source boundary. Generator outputs never become new sources.
const lastProducerTaskSQL = `SELECT source FROM audit_tasks
 WHERE audit_id=$1 AND workflow_alias=$2 AND source->>'kind'='continuation' ORDER BY ordinal DESC LIMIT 1`

// Read a fixed ordinal window, including gaps. Its consumed boundary is pinned
// on the ordinary continuation Task; each source is visited once per decision.
const continuationTasksSQL = `
WITH candidates AS MATERIALIZED (
 SELECT candidate.* FROM unnest($3::text[]) AS allowed(alias)
 CROSS JOIN LATERAL (
  SELECT task_id,ordinal FROM audit_tasks
   WHERE audit_id=$1 AND workflow_alias=allowed.alias AND ordinal>$2
     AND state='settled' AND source->>'kind'<>'continuation'
   ORDER BY ordinal LIMIT $4
 ) candidate
), selected AS MATERIALIZED (
 SELECT * FROM candidates ORDER BY ordinal LIMIT $4
)
SELECT source.* FROM selected CROSS JOIN LATERAL (
 SELECT task_id,ordinal,workflow_alias,hypothesis_snapshot,result,gap_code FROM audit_tasks
 WHERE task_id=selected.task_id AND ordinal=selected.ordinal AND state='settled'
 LIMIT 1
) AS source ORDER BY source.ordinal`

// GetRunCreationIntent resolves only IDs durably selected on its accepted Task.
const taskObservationsSQL = `SELECT task_id,ordinal,workflow_alias,hypothesis_snapshot,result,gap_code
 FROM audit_tasks WHERE audit_id=$1 AND task_id=ANY($2::text[])
 AND state='settled' AND source->>'kind'<>'continuation' ORDER BY ordinal`

// Enrich only the frozen IDs at Run creation. Selecting a continuation never
// consults origin hints. The indexed projection is part of the existing read.
const taskObservationOriginsSQL = `
SELECT task_id,ordinal,workflow_alias,hypothesis_snapshot,result,gap_code,
 CASE WHEN result IS NOT NULL AND run_id IS NOT NULL THEN (` + artifactpostgres.InputOriginsSQL + `) END
FROM (
 SELECT t.audit_id,t.task_id,t.ordinal,t.workflow_alias,t.hypothesis_snapshot,t.result,t.gap_code,e.run_id
 FROM audit_tasks t
 LEFT JOIN audit_executions e ON e.audit_id=t.audit_id AND e.execution_id=t.last_execution_id
 WHERE t.audit_id=$1 AND t.task_id=ANY($2::text[]) AND t.state='settled'
   AND t.source->>'kind'<>'continuation'
) selected ORDER BY ordinal`
