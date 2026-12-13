package runstore

// Money stays numeric until the wire. Unknown prices never contribute zero.
// An empty set of failures costs zero, unlike a set with no priced failures.
const failureSpendSQL = `jsonb_build_object(
 'amount',CASE WHEN count(*)=0 THEN '0' ELSE trim_scale(sum(amount))::text END,
 'partial',count(*) FILTER(WHERE coverage='partial'),
 'unavailable',count(*) FILTER(WHERE coverage='unavailable'),
 'basis',CASE WHEN bool_or(provider) AND bool_or(gateway) THEN 'mixed'
              WHEN bool_or(provider) THEN 'reported'
              WHEN bool_or(gateway) THEN 'estimated' ELSE 'none' END)`

// $1 owner, $2 evaluation discovery, $3 upper instant, $4 UTC days,
// $5 project, $6 cause, $7/$8 exclusive keyset, $9 fetch size.
// The project picker covers the whole current window. Cause selection narrows
// just the list. This prevents a filtered page from changing its denominator.
const failureOverviewSQL = `
WITH bounds AS (
 SELECT (($3::timestamptz AT TIME ZONE 'UTC')::date + 1 - $4::int)::timestamp AT TIME ZONE 'UTC' AS lo
), visible AS MATERIALIZED (
 SELECT run_id,project_id,state,finished_at,finished_at>=lo AS current_period
 FROM workflow_runs CROSS JOIN bounds
 WHERE owner_id=$1 AND state IN ('failed','cancelled','succeeded')
   AND finished_at>=lo-$4::int*interval '24 hours' AND finished_at<=$3
   AND ` + evalRunPredicate + `=$2::boolean
), scoped AS (
 SELECT * FROM visible WHERE ($5::text='' OR project_id=$5)
), available_projects AS (
 SELECT p.project_id,p.name FROM projects p
 JOIN (SELECT DISTINCT project_id FROM visible WHERE current_period) v USING(project_id)
 WHERE p.owner_id=$1
 ORDER BY (p.project_id=$5) DESC,p.name,p.project_id LIMIT 201
), failed AS (
 SELECT v.run_id,v.finished_at,v.project_id,
 CASE WHEN r.state_reason_code ~ '^[a-z][a-z0-9_]{0,127}$'
       AND r.state_reason_code NOT IN ('workflow_succeeded','worker_summarized')
      THEN r.state_reason_code ELSE 'unknown' END AS code,
 r.llm_cost AS cost
 FROM scoped v JOIN workflow_runs r USING(run_id)
 WHERE v.state='failed' AND v.current_period
), priced AS (
 SELECT f.*,
 -- Same known-zero and missing-report distinctions as BuildLLMCostSummary.
 CASE WHEN cost->>'currency'='USD' AND cost->>'pricedCalls'<>'0' THEN (cost->>'amount')::numeric
      WHEN NOT coalesce((cost->>'historicalGap')::boolean,true) AND cost->>'reports'<>'0'
        AND cost->>'calls'='0' AND cost->>'unknownReports'='0' THEN 0
      WHEN (cost='{}'::jsonb OR (cost->>'reports'='0' AND cost->>'historicalGap'='false'))
        AND NOT EXISTS(SELECT 1 FROM stage_executions s WHERE s.run_id=f.run_id) THEN 0 END AS amount,
 cost->>'providerCalls'<>'0' AS provider, cost->>'gatewayCalls'<>'0' AS gateway
 FROM failed f
), classified AS MATERIALIZED (
 SELECT run_id,project_id,finished_at,code,provider,gateway,amount,
 CASE WHEN amount IS NULL THEN 'unavailable'
      WHEN cost->>'historicalGap'='true' OR cost->>'unknownReports'<>'0'
        OR cost->>'calls'<>cost->>'pricedCalls' THEN 'partial' ELSE 'complete' END AS coverage
 FROM priced
), top_codes AS (
 SELECT code FROM classified GROUP BY code ORDER BY count(*) DESC,code LIMIT 6
), ranked AS (
 SELECT f.*,coalesce(t.code,'~other') AS bucket
 FROM classified f LEFT JOIN top_codes t USING(code)
), concentration AS (
 SELECT DISTINCT ON (bucket) bucket,p.name,count(*) AS failures
 FROM ranked f JOIN projects p ON p.project_id=f.project_id AND p.owner_id=$1
 WHERE $5::text=''
 GROUP BY bucket,p.project_id,p.name
 ORDER BY bucket,failures DESC,p.project_id
), reasons AS (
 SELECT bucket,count(*) AS n,` + failureSpendSQL + ` AS spend FROM ranked GROUP BY bucket
), calendar AS (
 SELECT (lo AT TIME ZONE 'UTC')::date + i AS day FROM bounds,generate_series(0,$4::int-1)i
), daily AS (
 SELECT (finished_at AT TIME ZONE 'UTC')::date AS day,count(*) AS n FROM classified GROUP BY 1
), page AS (
 SELECT * FROM ranked WHERE ($6::text='' OR bucket=$6)
   AND (finished_at,run_id)<(coalesce($7::timestamptz,'infinity'),$8::text)
 ORDER BY finished_at DESC,run_id DESC LIMIT $9
)
SELECT jsonb_build_object(
 'failed',count(*) FILTER(WHERE current_period AND state='failed'),
 'succeeded',count(*) FILTER(WHERE current_period AND state='succeeded'),
 'cancelled',count(*) FILTER(WHERE current_period AND state='cancelled'),
 'previousFailed',count(*) FILTER(WHERE NOT current_period AND state='failed'),
 'previousSucceeded',count(*) FILTER(WHERE NOT current_period AND state='succeeded'),
 'projectCount',count(DISTINCT project_id) FILTER(WHERE current_period),
 'affectedProjects',count(DISTINCT project_id) FILTER(WHERE current_period AND state='failed'),
 'spend',(SELECT ` + failureSpendSQL + ` FROM classified),
 'projects',coalesce((SELECT jsonb_agg(jsonb_build_object('projectId',project_id,'name',name) ORDER BY name,project_id)
 FROM (SELECT * FROM available_projects ORDER BY (project_id=$5) DESC,name,project_id LIMIT 200) choices),'[]'),
 'moreProjects',(SELECT count(*)>200 FROM available_projects),
 'daily',(SELECT jsonb_agg(jsonb_build_object('day',c.day,'failed',coalesce(d.n,0)) ORDER BY c.day)
 FROM calendar c LEFT JOIN daily d USING(day)),
 'causes',coalesce((SELECT jsonb_agg(jsonb_build_object('key',bucket,'failed',n,'spend',spend,
 'topProject',CASE WHEN failures IS NOT NULL THEN jsonb_build_object('name',name,'failed',failures) END)
 ORDER BY (bucket='~other'),n DESC,bucket) FROM reasons LEFT JOIN concentration USING(bucket)),'[]'),
 'items',coalesce((SELECT jsonb_agg(jsonb_build_object(
    'runId',f.run_id,'workflow',r.workflow_name||'@'||r.workflow_version,
    'projectName',coalesce(p.name,''),'finishedAt',f.finished_at,
    'stage',coalesce(last_stage.stage_name,''),'code',f.code,'amount',trim_scale(f.amount)::text,
    'basis',CASE WHEN provider AND gateway THEN 'mixed' WHEN provider THEN 'reported'
                 WHEN gateway THEN 'estimated' ELSE 'none' END,'coverage',coverage
 ) ORDER BY f.finished_at DESC,f.run_id DESC)
 FROM page f JOIN workflow_runs r ON r.run_id=f.run_id
 LEFT JOIN projects p ON p.project_id=f.project_id AND p.owner_id=$1
 LEFT JOIN LATERAL (SELECT stage_name FROM stage_executions s WHERE s.run_id=f.run_id
 ORDER BY created_at DESC,stage_execution_id DESC LIMIT 1) last_stage ON true),'[]'))
FROM scoped`
