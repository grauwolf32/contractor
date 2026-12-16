package findingintake

// A NULL durable Project means an owner-wide ordinary Run. An unavailable
// Project must fail the read instead of widening it to an owner-wide summary.
const reviewSummaryScopeSQL = `SELECT r.owner_id, r.project_id, transaction_timestamp()
 FROM stage_allocations a
 JOIN stage_executions s USING (stage_execution_id)
 JOIN workflow_runs r ON r.run_id=s.run_id
 WHERE a.allocation_id=$1 AND s.stage_execution_id=$2 AND r.run_id=$3
   AND a.logical_agent_name=$4 AND a.namespace=$5
   AND a.runtime_agent_id=$6 AND a.runtime_agent_instance_id=$7
   AND a.release_completed_at IS NULL AND r.state='running'
   AND r.publication_mode='ordinary' AND NOT contractor_eval_labels(r.metadata_labels)
   AND (r.project_id IS NULL OR EXISTS (
     SELECT 1 FROM projects p WHERE p.owner_id=r.owner_id AND p.project_id=r.project_id
       AND p.kind='project' AND p.lifecycle_state='active'
       AND NOT contractor_managed_eval_project(p.owner_id,p.project_id)))`

// Share the visibility predicates of review analytics. No document, title,
// evidence, identifier or user-authored text enters the aggregate result.
const reviewSummaryProjectsSQL = `WITH visible AS (
 SELECT project_id,name FROM projects
 WHERE owner_id=$1 AND ($2::text IS NULL OR project_id=$2)
   AND kind='project' AND lifecycle_state='active'
   AND NOT contractor_managed_eval_project(owner_id,project_id)
) `

// The existing Audit counters include the first revision. Reading them avoids
// scanning revision documents and double counting an edited hypothesis.
const reviewHypothesesSQL = reviewSummaryProjectsSQL + `
 SELECT coalesce(sum(hypothesis_count),0),coalesce(sum(hypothesis_revision_count),0),
        count(*),coalesce(sum(hypothesis_count) FILTER (
          WHERE state IN ('completed','cancelled','failed')),0)
 FROM audits a JOIN visible USING(project_id)
 WHERE a.owner_id=$1 AND a.state<>'deleting' AND a.hypothesis_count>0
   AND NOT contractor_eval_labels(coalesce(a.baseline_snapshot->'labels',a.input_selection->'labels'))`

// Group the four enum columns used by the shared presentation predicates.
// Each allows at most six values including absence (at most 1,296 buckets).
// EXISTS preserves canonical identity even for many sources of the same record.
const reviewFindingsSQL = reviewSummaryProjectsSQL + `
 SELECT f.state, f.analyst_verdict, f.severity_suggestion, f.analyst_severity, count(*)
 FROM project_findings f JOIN visible USING(project_id)
 WHERE f.owner_id=$1 AND EXISTS (
   SELECT 1 FROM project_finding_sources s
   WHERE s.project_id=f.project_id AND s.finding_id=f.finding_id AND s.eval_context IS NULL)
 GROUP BY 1,2,3,4`
