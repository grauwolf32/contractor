package runstore

// Exact live assignment for this stream. No lock is held over the transport.
// Upload locks the parent and source in this order again after the last frame.
const checkpointAssignmentSQL = `
SELECT s.stage_spec_snapshot
 FROM workflow_runs r
 JOIN stage_executions s ON s.run_id=r.run_id
 JOIN stage_allocations a ON a.stage_execution_id=s.stage_execution_id
 WHERE r.run_id=$1 AND s.stage_execution_id=$2 AND a.allocation_id=$3
 AND r.state='running' AND r.audit_execution_id IS NULL
 AND r.scheduler_claim_id IS NOT NULL AND r.scheduler_claim_expires_at>clock_timestamp()
 AND s.state='running' AND s.admitted_at IS NOT NULL AND a.release_attempted_at IS NULL
 AND a.logical_agent_name=$4 AND a.namespace=$5`
