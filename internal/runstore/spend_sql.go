package runstore

import "github.com/grauwolf32/contractor/internal/persistence/postgres"

// Empty sets are known zero. Nonempty sets without prices stay null.
// Keep the full-price subtotal separate for per-Run averages.
const spendTotalsSQL = `jsonb_build_object(
 'count',count(*),'amount',CASE WHEN count(*)=0 THEN '0' ELSE trim_scale(sum(amount))::text END,
 'completeAmount',trim_scale(coalesce(sum(amount) FILTER(WHERE coverage='complete'),0))::text,
 'partial',count(*) FILTER(WHERE coverage='partial'),
 'unavailable',count(*) FILTER(WHERE coverage='unavailable'),
 'pricedCalls',coalesce(sum(calls),0)::text)`

// $1 owner, $2 evaluation scope, $3 inclusive cutoff, $4 days, $5 Project.
// $6 grouping, $7 order, $8/$9 optional Run filter, $10/$11 keyset, $12 limit.
// Attribute a model/source's own charges before grouping back to one row
// per Run. Neither a multi-model Run nor a retry inflates global totals.
const spendSQL = runAnalyticsPeriodsSQL + `, by_source AS (
 SELECT CASE WHEN ` + evalRunPredicate + ` THEN 'eval' ELSE 'project' END AS run_scope,
 run_id,project_id,state,finished_at,workflow_name,workflow_version,llm_cost AS cost,
 (finished_at AT TIME ZONE 'UTC')::date AS day,cur
 FROM workflow_runs JOIN periods ON finished_at BETWEEN lower_at AND upper_at
 WHERE owner_id=$1 AND state IN ('failed','cancelled','succeeded')
), visible AS MATERIALIZED (
 SELECT * FROM by_source WHERE $2::text='all' OR run_scope=coalesce(nullif($2,''),'project')
), available_projects AS (
 SELECT p.project_id,p.name FROM projects p
 JOIN (SELECT DISTINCT project_id FROM visible WHERE cur) v USING(project_id)
 WHERE p.owner_id=$1 ORDER BY (p.project_id=$5) DESC,p.name,p.project_id LIMIT 201
), priced AS (
 SELECT f.*,coalesce((cost->>'pricedCalls')::numeric,0) calls,
 coalesce(project_id,'~standalone') AS project_key,` + runPriceSQL + `
 FROM visible f WHERE $5::text='' OR project_id=$5
), base AS MATERIALIZED (
 SELECT priced.*,` + runCoverageSQL + ` FROM priced
), charges AS MATERIALIZED (
 SELECT b.run_id,b.cur,b.coverage,
 CASE WHEN g->>'model'='' THEN 'other' ELSE 'model:'||(g->>'model') END AS model,
 CASE g->>'source' WHEN 'provider' THEN 'reported' ELSE 'estimated' END AS source,
 (g->>'amount')::numeric AS amount,(g->>'calls')::numeric AS calls
 FROM base b CROSS JOIN LATERAL jsonb_array_elements(b.cost->'groups') g
 WHERE b.calls>0 AND g->>'calls'<>'0' AND (b.cur OR $6='model')
), ` + spendModelUsageSQL + `, attributed AS (
 SELECT run_id,amount,calls,coverage FROM model_rows
 WHERE cur AND $8='model' AND model=$9
 UNION ALL
 SELECT run_id,sum(amount),sum(calls),coverage FROM charges
 WHERE cur AND $8='source' AND source=$9 GROUP BY run_id,coverage
), selected AS MATERIALIZED (
 SELECT b.run_id,b.finished_at,coalesce(a.coverage,b.coverage) AS coverage,
 CASE WHEN a.run_id IS NULL THEN b.amount ELSE a.amount END AS amount,coalesce(a.calls,b.calls) AS calls
 FROM base b LEFT JOIN attributed a USING(run_id)
 WHERE cur AND CASE $8::text WHEN '' THEN true WHEN 'project' THEN project_key=$9
 WHEN 'workflow' THEN workflow_name=$9 WHEN 'day' THEN to_char(day,'YYYY-MM-DD')=$9
 WHEN 'state' THEN state=$9 WHEN 'coverage' THEN b.coverage=$9 ELSE a.run_id IS NOT NULL END
), totals AS (
 SELECT (SELECT ` + spendTotalsSQL + ` FROM base WHERE cur) AS now_total,
 (SELECT ` + spendTotalsSQL + ` FROM base WHERE NOT cur) AS old_total,
 NOT EXISTS(SELECT 1 FROM base WHERE coverage<>'complete') AS comparable
), buckets AS (
 SELECT 'workflow' AS kind,workflow_name AS key,cur,coverage,amount,calls,finished_at FROM base
 UNION ALL SELECT 'project',project_key,cur,coverage,amount,calls,finished_at FROM base WHERE $6='project'
 UNION ALL SELECT 'model',model,cur,coverage,amount,calls,NULL FROM model_rows WHERE $6='model'
 UNION ALL SELECT 'run',run_id,true,coverage,amount,calls,finished_at FROM selected WHERE $6='run'
), grouped AS (
 SELECT kind,key,cur,` + spendTotalsSQL + ` AS stats,sum(amount) AS price,count(*) AS n,
 CASE WHEN kind='model' THEN sum(amount)/nullif(sum(calls),0)
 ELSE avg(amount) FILTER(WHERE coverage='complete') END AS unit_price,
 max(finished_at) AS latest FROM buckets GROUP BY kind,key,cur
), compared AS (
 SELECT a.*,coalesce(b.stats,(SELECT ` + spendTotalsSQL + ` FROM base WHERE false)) AS prior,
 CASE WHEN comparable THEN a.price-coalesce(b.price,0) END AS delta
 FROM grouped a CROSS JOIN totals LEFT JOIN grouped b ON a.kind=b.kind AND a.key=b.key AND NOT b.cur
 WHERE a.cur
), ranked AS (
 SELECT c.*,coalesce(CASE $7::text WHEN 'count' THEN n WHEN 'latest' THEN extract(epoch FROM latest)
 WHEN 'average' THEN unit_price WHEN 'change' THEN coalesce(delta,price) ELSE price END,'-Infinity'::numeric) AS score,
 encode(sha256(convert_to(key,'UTF8')),'hex') AS tie FROM compared c WHERE kind=$6
), page AS MATERIALIZED (
 SELECT * FROM ranked WHERE $10::text='' OR (score,tie)<(nullif($10,'')::numeric,$11::text)
 ORDER BY score DESC,tie DESC LIMIT $12
), calendar AS (
 SELECT hi-$4+i AS day FROM bounds,generate_series(0,$4::int-1)i
), daily AS (
 SELECT day,count(*) AS n,trim_scale(sum(amount))::text AS amount,
 CASE WHEN count(*) FILTER(WHERE state='succeeded')=0 THEN '0'
 ELSE trim_scale(sum(amount) FILTER(WHERE state='succeeded'))::text END AS succeeded,
 CASE WHEN count(*) FILTER(WHERE state='failed')=0 THEN '0'
 ELSE trim_scale(sum(amount) FILTER(WHERE state='failed'))::text END AS failed,
 CASE WHEN count(*) FILTER(WHERE state='cancelled')=0 THEN '0'
 ELSE trim_scale(sum(amount) FILTER(WHERE state='cancelled'))::text END AS cancelled
 FROM base GROUP BY day
), names AS (
 SELECT run_id,CASE WHEN count(DISTINCT model)>1 THEN count(DISTINCT model)||' models'
 WHEN min(model)='other' THEN 'Other models' WHEN min(model)='unattributed' THEN 'Unattributed'
 ELSE substr(min(model),7) END AS model,
 CASE WHEN bool_or(provider) AND bool_or(gateway) THEN 'mixed' WHEN bool_or(provider) THEN 'reported'
 WHEN bool_or(gateway) THEN 'estimated' ELSE 'none' END AS basis
 FROM (
 SELECT run_id, model,provider,gateway FROM model_rows WHERE $8<>'source' AND ($8<>'model' OR model=$9)
 UNION ALL SELECT run_id,model,source='reported',source='estimated' FROM charges WHERE $8='source' AND source=$9
 ) names JOIN page ON kind='run' AND key=run_id
 GROUP BY run_id
), ` + spendPageTokensSQL + `
SELECT jsonb_build_object(
 'promptCache',(SELECT ` + postgres.PromptCacheAggregateSQL + `
 FROM (SELECT cost->'promptCache' AS cache_data, ` + postgres.PromptCacheGapSQL + ` AS cache_gap FROM base WHERE cur) c),
 'current',now_total,'previous',old_total,
 'failed',(SELECT ` + spendTotalsSQL + ` FROM base WHERE cur AND state='failed'),
 'selection',(SELECT ` + spendTotalsSQL + ` FROM selected),
 'reported',(SELECT trim_scale(sum(amount))::text FROM charges WHERE cur AND source='reported'),
 'estimated',(SELECT trim_scale(sum(amount))::text FROM charges WHERE cur AND source='estimated'),
 'daily',(SELECT jsonb_agg(jsonb_build_object('day',c.day,'count',coalesce(d.n,0),
 'amount',CASE WHEN d.n IS NULL THEN '0' ELSE d.amount END,
 'previous',CASE WHEN p.n IS NULL THEN '0' ELSE p.amount END,
 'succeeded',CASE WHEN d.n IS NULL THEN '0' ELSE d.succeeded END,
 'failed',CASE WHEN d.n IS NULL THEN '0' ELSE d.failed END,
 'cancelled',CASE WHEN d.n IS NULL THEN '0' ELSE d.cancelled END) ORDER BY c.day)
 FROM calendar c LEFT JOIN daily d ON d.day=c.day LEFT JOIN daily p ON p.day=c.day-$4),
 'projects',coalesce((SELECT jsonb_agg(jsonb_build_object('projectId',project_id,'name',name) ORDER BY name,project_id)
 FROM (SELECT * FROM available_projects ORDER BY (project_id=$5) DESC,name,project_id LIMIT 200) choices),'[]'),
 'byScope',CASE WHEN $2='all' THEN (SELECT jsonb_object_agg(run_scope,stats)
 FROM (SELECT run_scope,` + spendTotalsSQL + ` AS stats FROM base WHERE cur GROUP BY run_scope) split) END,
 'moreProjects',(SELECT count(*)>200 FROM available_projects),
 'driver',(SELECT jsonb_build_object('key',key,'name',key,'current',stats,'previous',prior) FROM compared
 WHERE kind='workflow' AND price IS NOT NULL
 ORDER BY greatest(delta,0) DESC,price DESC,key LIMIT 1),
 'items',coalesce((SELECT jsonb_agg(jsonb_build_object('key',a.key,'current',stats,'previous',prior,
 'name',CASE a.kind WHEN 'project' THEN coalesce(p.name,'Standalone')
 WHEN 'model' THEN CASE WHEN a.key='other' THEN 'Other models' WHEN a.key='unattributed' THEN 'Unattributed' ELSE substr(a.key,7) END
 WHEN 'run' THEN r.workflow_name ELSE a.key END,
 'usage',CASE WHEN a.kind IN ('model','run') THEN jsonb_build_object('coverage',coalesce(t.coverage,'unavailable'),
 'inputTokens',t.inputs,'outputTokens',t.outputs,'totalTokens',t.tokens,'promptCache',t.cache_data) END,
 'run',CASE WHEN a.kind='run' THEN jsonb_build_object('workflow',r.workflow_name||'@'||r.workflow_version,
 'state',r.state,'finishedAt',r.finished_at,'projectName',coalesce(p.name,'Standalone'),
 'model',coalesce(m.model,'Unknown'),'inputTokens',t.inputs,'outputTokens',t.outputs,
 'basis',coalesce(m.basis,'none')) END
 ) ORDER BY a.score DESC,a.tie DESC)
 FROM page a LEFT JOIN base r ON a.kind='run' AND r.run_id=a.key
 LEFT JOIN projects p ON p.owner_id=$1 AND p.project_id=CASE a.kind WHEN 'project' THEN a.key ELSE r.project_id END
 LEFT JOIN names m ON m.run_id=r.run_id LEFT JOIN tokens t ON t.key=a.key),'[]')),
 ARRAY(SELECT score::text FROM page ORDER BY page.score DESC,tie DESC),
 ARRAY(SELECT tie FROM page ORDER BY score DESC,tie DESC)
FROM totals`
