package runstore

// A single cohort for the averages and the nearest-rank P90. Durations are
// milliseconds. Keep invalid or absent starts out of all four measures.
const timingTotalsSQL = `jsonb_build_object(
 'count',count(*),'timed',count(elapsed),
 'beforeMs',avg(pre),'afterMs',avg(post),'elapsedMs',avg(elapsed),
 'p90Ms',percentile_disc(0.9) WITHIN GROUP (ORDER BY elapsed))`

// Two complete UTC windows. The page key is independent of the grouping
// order, including for ties, missing measurements and negative changes.
// The overview, slowdown and day series never depend on the drill-down.
const performanceSQL = `
WITH bounds AS (
 SELECT ($3::timestamptz AT TIME ZONE 'UTC')::date AS hi
), by_source AS (
 SELECT CASE WHEN ` + evalRunPredicate + ` THEN 'eval' ELSE 'project' END AS run_scope,
 run_id,project_id,state,created_at,started_at,finished_at,workflow_name,workflow_version,
 (finished_at AT TIME ZONE 'UTC')::date AS day,hi
 FROM workflow_runs CROSS JOIN bounds
 WHERE owner_id=$1 AND state IN ('failed','cancelled','succeeded')
   AND finished_at>=((hi-2*$4::int)::timestamp AT TIME ZONE 'UTC')
   AND finished_at<(hi::timestamp AT TIME ZONE 'UTC')
), visible AS MATERIALIZED (
 SELECT * FROM by_source WHERE $2::text='all' OR run_scope=coalesce(nullif($2,''),'project')
), available_projects AS (
 SELECT p.project_id,p.name FROM projects p
 JOIN (SELECT DISTINCT project_id FROM visible WHERE day>=hi-$4) v USING(project_id)
 WHERE p.owner_id=$1 ORDER BY (p.project_id=$5) DESC,p.name,p.project_id LIMIT 201
), base AS MATERIALIZED (
 SELECT *,day>=hi-$4 AS cur,coalesce(project_id,'~standalone') AS project_key,
 CASE WHEN started_at BETWEEN created_at AND finished_at THEN extract(epoch FROM started_at-created_at)*1000 END pre,
 CASE WHEN started_at BETWEEN created_at AND finished_at THEN extract(epoch FROM finished_at-started_at)*1000 END post,
 CASE WHEN started_at BETWEEN created_at AND finished_at THEN extract(epoch FROM finished_at-created_at)*1000 END elapsed
 FROM visible WHERE $5::text='' OR project_id=$5
), totals AS (
 SELECT (SELECT ` + timingTotalsSQL + ` FROM base WHERE cur) AS now_total,
        (SELECT ` + timingTotalsSQL + ` FROM base WHERE NOT cur) AS old_total
), selected AS MATERIALIZED (
 SELECT b.* FROM base b CROSS JOIN totals
 WHERE cur AND CASE $8::text WHEN '' THEN true WHEN 'project' THEN project_key=$9
 WHEN 'workflow' THEN workflow_name=$9 WHEN 'day' THEN to_char(day,'YYYY-MM-DD')=$9
 WHEN 'timing' THEN CASE $9 WHEN 'missing' THEN elapsed IS NULL
 ELSE elapsed >= (now_total->>'p90Ms')::numeric END END
), grouped AS (
 SELECT k.kind,k.key,b.cur,` + timingTotalsSQL + ` AS stats,
 avg(elapsed) AS mean, count(elapsed) AS timed
 FROM base b CROSS JOIN LATERAL (VALUES ('workflow',b.workflow_name),('project',b.project_key)) k(kind,key)
 WHERE k.kind='workflow' OR $6='project'
 GROUP BY k.kind,k.key,b.cur
), compared AS (
 SELECT a.*,coalesce(b.stats,(SELECT ` + timingTotalsSQL + ` FROM base WHERE false)) AS prior,
 a.mean-b.mean AS delta,b.timed AS prev_timed
 FROM grouped a LEFT JOIN grouped b ON a.kind=b.kind AND a.key=b.key AND NOT b.cur
 WHERE a.cur
), candidates AS (
 SELECT key,stats,prior, CASE $7::text WHEN 'count' THEN (stats->>'count')::numeric
 WHEN 'p90' THEN (stats->>'p90Ms')::numeric WHEN 'change' THEN delta ELSE mean END AS score
 FROM compared WHERE kind=$6::text
 UNION ALL
 SELECT run_id,NULL,NULL, CASE $7 WHEN 'before' THEN pre WHEN 'after' THEN post ELSE elapsed END
 FROM selected WHERE $6='run'
), ranked AS (
 SELECT key,stats,prior,coalesce(score,'-Infinity'::numeric) score,encode(sha256(convert_to(key,'UTF8')),'hex') tie
 FROM candidates
), page AS MATERIALIZED (
 SELECT * FROM ranked WHERE $10::text='' OR (score,tie)<(nullif($10,'')::numeric,$11::text)
 ORDER BY score DESC,tie DESC LIMIT $12
), calendar AS (
 SELECT hi-$4+i AS day FROM bounds,generate_series(0,$4::int-1)i
), daily AS (
 SELECT day,` + timingTotalsSQL + ` AS stats FROM base WHERE cur GROUP BY day
)
SELECT jsonb_build_object(
 'current',now_total,'previous',old_total,'selected',(SELECT count(*) FROM selected),
 'daily',(SELECT jsonb_agg(jsonb_build_object('day',c.day,'stats',
 coalesce(d.stats,(SELECT ` + timingTotalsSQL + ` FROM base WHERE false))) ORDER BY c.day)
 FROM calendar c LEFT JOIN daily d USING(day)),
 'projects',coalesce((SELECT jsonb_agg(jsonb_build_object('projectId',project_id,'name',name) ORDER BY name,project_id)
 FROM (SELECT * FROM available_projects ORDER BY (project_id=$5) DESC,name,project_id LIMIT 200) choices),'[]'),
 'byScope',CASE WHEN $2='all' THEN (SELECT jsonb_object_agg(run_scope,stats)
 FROM (SELECT run_scope,` + timingTotalsSQL + ` AS stats FROM base WHERE cur GROUP BY run_scope) split) END,
 'moreProjects',(SELECT count(*)>200 FROM available_projects),
 'driver',(SELECT jsonb_build_object('key',key,'name',key,'current',stats,'previous',prior) FROM compared
 WHERE kind='workflow' AND timed>=3 AND prev_timed>=3 AND delta>0 ORDER BY delta DESC,key LIMIT 1),
 'items',coalesce((SELECT jsonb_agg(jsonb_build_object('key',a.key,'current',stats,'previous',prior,
 'name',CASE $6 WHEN 'project' THEN coalesce(p.name,'Standalone')
 WHEN 'run' THEN r.workflow_name||'@'||r.workflow_version ELSE a.key END,
 'run',CASE WHEN $6='run' THEN jsonb_build_object('createdAt',r.created_at,'startedAt',r.started_at,
 'state',r.state,'finishedAt',r.finished_at,'projectName',coalesce(p.name,'Standalone')) END
 ) ORDER BY a.score DESC,a.tie DESC)
 FROM page a LEFT JOIN selected r ON $6='run' AND r.run_id=a.key
 LEFT JOIN projects p ON p.owner_id=$1 AND p.project_id=CASE $6 WHEN 'project' THEN a.key ELSE r.project_id END),'[]')),
 ARRAY(SELECT score::text FROM page ORDER BY page.score DESC,tie DESC),
 ARRAY(SELECT tie FROM page ORDER BY score DESC,tie DESC)
FROM totals`
