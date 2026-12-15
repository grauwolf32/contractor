package evalstore

import "github.com/grauwolf32/contractor/internal/persistence/postgres"

// Read the owner's frozen matrix and its unique parent submission per member.
// The parent Audit already includes its child Runs. Grouping sets return the
// experiment and both arms in one snapshot, independent of view pagination.
const memberCostsCTE = `
parent AS (
  SELECT m.ordinal,m.case_id,m.sample,m.variant_id, sub.state AS submission, sub.execution_id,
         COALESCE(r.llm_cost, a.llm_cost) AS cost,
         CASE WHEN r.run_id IS NOT NULL THEN
              EXISTS (SELECT 1 FROM stage_executions s WHERE s.run_id = r.run_id)
              WHEN a.audit_id IS NOT NULL THEN
              EXISTS (SELECT 1 FROM audit_executions x WHERE x.audit_id = a.audit_id)
              ELSE true END AS has_work,
         (sub.state = 'intent' OR r.state NOT IN ('succeeded','failed','cancelled')
          OR a.state IN ('active','finalizing','cancelling') OR a.outstanding_run_count > 0) AS pending
    FROM eval_experiments e JOIN metric_source ms ON ms.experiment_id=e.experiment_id
    LEFT JOIN eval_members m ON m.experiment_id = e.experiment_id
    LEFT JOIN eval_submissions sub ON sub.experiment_id = m.experiment_id AND sub.member_id = m.member_id
    LEFT JOIN workflow_runs r ON m.execution_kind = 'run' AND r.run_id = sub.execution_id AND r.owner_id = e.owner_id
    LEFT JOIN audits a ON m.execution_kind = 'audit' AND a.audit_id = sub.execution_id AND a.owner_id = e.owner_id
   WHERE e.owner_id=$1
), amounts AS (
  SELECT ordinal,case_id,sample,variant_id, (execution_id IS NOT NULL OR submission = 'intent') AS started, pending,
         cost->'promptCache' AS cache_data, ` + postgres.PromptCacheGapSQL + ` AS cache_gap,
         CASE WHEN cost IS NULL THEN NULL
              WHEN COALESCE(cost->>'pricedCalls','0') <> '0' THEN (cost->>'amount')::numeric
              WHEN COALESCE(cost->>'historicalGap','false') = 'false'
               AND COALESCE(cost->>'unknownReports','0') = '0'
               AND COALESCE(cost->>'calls','0') = '0'
               AND (COALESCE(cost->>'reports','0') <> '0' OR NOT has_work) THEN 0
         END AS amount,
         (cost->>'historicalGap' = 'true' OR cost->>'unknownReports' <> '0'
          OR cost->>'calls' <> cost->>'pricedCalls') AS partial,
         cost->>'providerCalls' <> '0' AS reported, cost->>'gatewayCalls' <> '0' AS estimated
    FROM parent
)`

// Aggregate all parent ledgers before any pagination.
const evalCostSQL = "WITH metric_source AS (SELECT $2::text AS experiment_id)," + memberCostsCTE + `
SELECT variant_id, count(*) FILTER (WHERE started) AS executions,
       count(amount) AS priced, CASE WHEN count(*) FILTER (WHERE started) = 0 THEN '0'
         ELSE trim_scale(sum(amount))::text END AS amount,
       coalesce(bool_or(started AND (amount IS NULL OR partial)),false) AS gaps,
       coalesce(bool_or(pending),false), coalesce(bool_or(reported),false), coalesce(bool_or(estimated),false)
  FROM amounts GROUP BY GROUPING SETS ((),(variant_id))
HAVING count(*)>0 AND (GROUPING(variant_id)=1 OR variant_id IS NOT NULL)
 ORDER BY variant_id NULLS FIRST`
