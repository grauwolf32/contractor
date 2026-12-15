package runstore

// The caller has locked the Run and its admitted Stage. Take both times
// from one database clock sample, once, within the opening transaction.
const inputClockSQL = `
WITH instant AS MATERIALIZED (SELECT clock_timestamp() AS t)
SELECT t + $1::int * interval '1 second',
       floor(extract(epoch FROM ($2::timestamptz - t))*1000000)::bigint
FROM instant`

// Serialize writers under the global input capacity key. These two partial
// index probes read at most 32 and 1024 keys respectively, never any bodies.
const inputCapacitySQL = `
SELECT NOT EXISTS (SELECT 1 FROM workflow_runs WHERE awaiting_input AND owner_id=$1 OFFSET 31)
   AND NOT EXISTS (SELECT 1 FROM workflow_runs WHERE awaiting_input OFFSET 1023)`

// Subject, question, expiry and readiness are authenticated together.
// Answer and expiration both lock the owner Run before testing database time.
const readInputSQL = `
SELECT owner_id, input_stage_id, input_key_id, input_body,
       input_expires_at, input_remaining_us, input_answered_at
FROM workflow_runs WHERE run_id=$1 AND input_stage_id IS NOT NULL`

// Only the next execution named by the source transition may read a reply.
// A retried or explicitly resumed consumer must descend from that exact
// target. The schema fixes each stage name and attempt to one lineage.
const inputConsumerSQL = `
SELECT EXISTS (
 SELECT 1 FROM workflow_runs r
 JOIN stage_executions s ON s.stage_execution_id=r.input_stage_id AND s.run_id=r.run_id
 JOIN stage_executions original ON original.stage_execution_id=s.transition_target_execution_id AND original.run_id=r.run_id
 JOIN stage_executions t ON t.stage_execution_id=$2 AND t.run_id=r.run_id
 WHERE r.run_id=$1 AND r.state='running' AND r.input_answered_at IS NOT NULL
   AND s.stage_name=$3 AND s.transition_action='next'
   AND s.transition_target_stage_name=t.stage_name AND original.stage_name=t.stage_name AND t.attempt>=original.attempt
   AND t.state='running')`
