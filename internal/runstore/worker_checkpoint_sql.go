package runstore

// Exact live assignment for this stream. No lock is held over the transport.
// Upload locks the parent and source in this order again after the last frame.
// Model results can precede the durable clearing of a route wait (SCH-R107).
const checkpointAssignmentSQL = `
SELECT s.stage_spec_snapshot, s.admitted_at
 FROM workflow_runs r
 JOIN stage_executions s ON s.run_id=r.run_id
 JOIN stage_allocations a ON a.stage_execution_id=s.stage_execution_id
 WHERE r.run_id=$1 AND s.stage_execution_id=$2 AND a.allocation_id=$3
 AND r.state IN ('running','waiting') AND r.audit_execution_id IS NULL AND r.publication_mode='ordinary'
 AND NOT EXISTS (SELECT 1 FROM projects p WHERE p.project_id=r.project_id AND p.kind='evaluation')
 AND r.scheduler_claim_id IS NOT NULL AND r.scheduler_claim_expires_at>clock_timestamp()
 AND s.state='running' AND s.admitted_at IS NOT NULL AND a.release_attempted_at IS NULL
 AND a.logical_agent_name=$4 AND a.namespace=$5`

// Both checks are serialized with creation of owner waits. Limit all live
// generations, including unacknowledged uploads and admitted continuations.
const checkpointCapacitySQL = `
SELECT NOT EXISTS (SELECT 1 FROM workflow_runs WHERE worker_checkpoint IS NOT NULL AND owner_id=$1 OFFSET 31)
   AND NOT EXISTS (SELECT 1 FROM workflow_runs WHERE worker_checkpoint IS NOT NULL OFFSET 1023)`

// Read authorization also checks the committed edge and remaining time.
const checkpointReceiverSQL = `
SELECT EXISTS (
 SELECT 1 FROM workflow_runs r LEFT JOIN stage_executions q ON q.run_id=r.run_id AND q.stage_execution_id=r.input_stage_id
 WHERE r.run_id=$1 AND r.state IN ('running','waiting') AND r.input_answered_at IS NOT NULL AND r.input_active_until>clock_timestamp()
 AND r.worker_checkpoint#>>'{artifact,revision}'=$5
 AND (($3 AND r.worker_checkpoint->>'source'=$2 AND r.worker_checkpoint->>'allocation'=$4)
      OR (NOT $3 AND q.transition_action='next' AND q.transition_target_execution_id=$2))
 AND r.worker_checkpoint->>'phase'='resume' AND r.worker_checkpoint->>'holder'=$2)`

// The deadline and owning generation are selected under one Run lock.
// The normal terminal transition also clears the short-lived claim.
const claimExpiredUploadSQL = `
WITH candidate AS (
 SELECT run_id FROM workflow_runs
 WHERE worker_checkpoint->>'phase'='uploaded' AND state IN ('running','waiting')
  AND (worker_checkpoint->>'deadlineUs')::bigint<=floor(extract(epoch from statement_timestamp())*1000000)::bigint
  AND (scheduler_claim_id IS NULL OR scheduler_claim_expires_at<=clock_timestamp())
  AND NOT(run_id=ANY(COALESCE($3::text[],'{}')))
 ORDER BY (worker_checkpoint->>'deadlineUs')::bigint,run_id
 LIMIT 1 FOR UPDATE SKIP LOCKED
)
UPDATE workflow_runs r SET scheduler_claim_id=$1,scheduler_claimed_at=clock_timestamp(),
 scheduler_claim_expires_at=clock_timestamp()+($2::bigint*interval '1 microsecond')
FROM candidate c WHERE r.run_id=c.run_id RETURNING r.run_id`

// Claim one overdue local holder independently of Queue Pause and lane
// occupancy. The Scheduler's usual exclusion set and claim renewal apply.
const claimExpiredAuthorSQL = `
WITH candidate AS (
 SELECT run_id FROM workflow_runs
 WHERE worker_checkpoint ? 'holdUntilUs' AND worker_checkpoint->>'phase' IN ('holding','accepted') AND state='running'
  AND (worker_checkpoint->>'holdUntilUs')::bigint<=floor(extract(epoch from statement_timestamp())*1000000)::bigint
  AND (scheduler_claim_id IS NULL OR scheduler_claim_expires_at<=clock_timestamp())
  AND NOT(run_id=ANY(COALESCE($3::text[],'{}')))
 ORDER BY (worker_checkpoint->>'holdUntilUs')::bigint,run_id
 LIMIT 1 FOR UPDATE SKIP LOCKED
)
UPDATE workflow_runs r SET scheduler_claim_id=$1,scheduler_claimed_at=clock_timestamp(),
 scheduler_claim_expires_at=clock_timestamp()+($2::bigint*interval '1 microsecond')
FROM candidate c WHERE r.run_id=c.run_id RETURNING `
