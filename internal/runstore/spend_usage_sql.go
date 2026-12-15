package runstore

import "github.com/grauwolf32/contractor/internal/persistence/postgres"

// Price groups are physical attempts. Token groups are logical usage.
// Reduce each to one row per Run and model before joining them. Never use
// price presence to decide whether a token count exists.
const spendModelUsageSQL = `
observations AS MATERIALIZED (
 SELECT b.run_id,b.cur,u.key AS model,
 u.value->'cache' AS cache_data,
 (coalesce(u.value#>>'{cache,covered}','0')<>u.value->>'parts'
  OR ` + postgres.PromptCacheGapSQL + `) AS cache_gap,
 CASE WHEN u.value#>>'{input,known}'<>'0' THEN (u.value#>>'{input,value}')::numeric END inputs,
 CASE WHEN u.value#>>'{output,known}'<>'0' THEN (u.value#>>'{output,value}')::numeric END outputs,
 CASE WHEN u.value#>>'{total,known}'<>'0' THEN (u.value#>>'{total,value}')::numeric END tokens,
 u.value->>'partial'<>'0' OR b.cost#>>'{usage,missing}'<>'0' OR b.cost->>'historicalGap'='true' AS gap
 FROM base b CROSS JOIN LATERAL jsonb_each(b.cost#>'{usage,groups}') u
 WHERE u.value->>'parts'<>'0' AND ($6='model' OR ($6='run' AND b.cur))
), model_charges AS (
 SELECT run_id,cur,model,sum(amount) amount,sum(calls) calls,
 bool_or(source='reported') provider,bool_or(source='estimated') gateway
 FROM charges WHERE $6='model' OR ($6='run' AND cur)
 GROUP BY run_id,cur,model
), model_parts AS MATERIALIZED (
 SELECT run_id,cur,model,c.amount,c.calls,c.provider,c.gateway,u.inputs,u.outputs,u.tokens,u.gap,u.cache_data,coalesce(u.cache_gap,true) cache_gap
 FROM model_charges c FULL JOIN observations u USING(run_id,cur,model)
), named_models AS (
 SELECT model FROM model_parts WHERE cur AND model LIKE 'model:%'
 GROUP BY model ORDER BY sum(amount) DESC NULLS LAST,model COLLATE "C" LIMIT 64
), model_rows AS MATERIALIZED (
 SELECT p.run_id,p.cur,
 CASE WHEN p.model='unattributed' OR n.model IS NOT NULL THEN p.model ELSE 'other' END AS model,
 CASE WHEN sum(p.amount) IS NULL THEN 'unavailable' ELSE b.coverage END coverage,
 sum(p.amount) amount,coalesce(sum(p.calls),0) calls,bool_or(p.provider) provider,bool_or(p.gateway) gateway,
 ` + postgres.PromptCacheAggregateSQL + ` AS cache_data,
 sum(inputs) inputs,sum(outputs) outputs,sum(tokens) tokens,bool_or(coalesce(gap,true)) gap
 FROM model_parts p JOIN base b ON b.run_id=p.run_id LEFT JOIN named_models n ON n.model=p.model
 GROUP BY p.run_id,p.cur,3,b.coverage
)`

// Model drill-down uses only the selected model. Other Run views use the
// whole Run, since a price source is not a token dimension.
const spendPageTokensSQL = `
token_rows AS (
 SELECT p.key,m.inputs,m.outputs,m.tokens,m.gap,m.cache_data,coalesce(m.cache_data->>'coverage'='partial',true) AS cache_gap
 FROM page p JOIN model_rows m ON p.kind='model' AND p.key=m.model AND m.cur
 UNION ALL
 SELECT p.key,m.inputs,m.outputs,m.tokens,m.gap,m.cache_data,coalesce(m.cache_data->>'coverage'='partial',true) AS cache_gap
 FROM page p JOIN model_rows m ON p.kind='run' AND p.key=m.run_id
 WHERE $8='model' AND m.model=$9
 UNION ALL
 SELECT p.key,o.inputs,o.outputs,o.tokens,o.gap,o.cache_data,o.cache_gap
 FROM page p JOIN observations o ON p.kind='run' AND p.key=o.run_id WHERE $8<>'model'
 UNION ALL
 -- Retained legacy diagnostics can establish a direct subtotal only.
 SELECT b.run_id,
 sum((m.summary->>'inputTokens')::numeric),sum((m.summary->>'outputTokens')::numeric),
 sum((m.summary->>'totalTokens')::numeric),true,NULL::jsonb,true
 FROM page p JOIN base b ON p.kind='run' AND b.run_id=p.key
 JOIN stage_executions s ON s.run_id=b.run_id
 JOIN stage_metrics m USING(stage_execution_id)
 WHERE b.cost->'usage' IS NULL AND m.expires_at>now() AND $8<>'model'
 GROUP BY b.run_id
 HAVING count(m.summary->>'inputTokens')+count(m.summary->>'outputTokens')+count(m.summary->>'totalTokens')>0
 UNION ALL
 SELECT p.key,0,0,0,false,NULL::jsonb,false FROM page p JOIN base b ON p.kind='run' AND p.key=b.run_id
 WHERE $8<>'model' AND b.cost#>>'{usage,missing}'='0' AND b.cost->>'historicalGap'='false'
 AND b.cost->>'calls'='0' AND b.cost->>'reports'<>'0'
), tokens AS (
 SELECT key,` + postgres.PromptCacheAggregateSQL + ` AS cache_data,sum(inputs)::text inputs,sum(outputs)::text outputs,sum(tokens)::text tokens,
 CASE WHEN count(inputs)+count(outputs)+count(tokens)=0 THEN 'unavailable'
 WHEN bool_or(gap OR inputs IS NULL OR outputs IS NULL OR tokens IS NULL) THEN 'partial'
 ELSE 'complete' END coverage FROM token_rows GROUP BY key
)`
