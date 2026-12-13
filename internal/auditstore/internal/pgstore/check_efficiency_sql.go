package pgstore

// Charge each terminal Check once from its inclusive ledger. A retained
// receipt may have several Check memberships but only one original Check.
const checkEfficiencySQL = analyticsBaseSQL + `,
outcomes AS (
 SELECT audit_id,count(*) FILTER(WHERE state='confirmed') AS confirmed,
   count(*) FILTER(WHERE state IN ('confirmed','rejected','duplicate')) AS reviewed,
   count(*) FILTER(WHERE state='review') AS review,count(*) FILTER(WHERE state='needs-evidence') AS evidence
 FROM canonical WHERE audit_id IS NOT NULL GROUP BY audit_id
), priced AS (
 SELECT f.*,o.confirmed,o.reviewed,o.review,o.evidence,
   CASE WHEN cost->>'currency'='USD' AND cost->>'pricedCalls'<>'0' THEN (cost->>'amount')::numeric
    WHEN cost->>'historicalGap'='false' AND cost->>'reports'<>'0'
      AND cost->>'calls'='0' AND cost->>'unknownReports'='0' THEN 0
    WHEN (cost='{}'::jsonb OR (cost->>'reports'='0' AND cost->>'historicalGap'='false'))
      AND NOT EXISTS(SELECT 1 FROM audit_executions e WHERE e.audit_id=f.audit_id) THEN 0 END AS amount,
   cost->>'historicalGap'='true' OR cost->>'unknownReports'<>'0'
    OR cost->>'calls'<>cost->>'pricedCalls' OR outstanding_run_count>0 AS partial,
   cost->>'gatewayCalls'<>'0' AS estimated
 FROM finished f LEFT JOIN outcomes o USING(audit_id)
), grouped AS (
 SELECT dimension,key,max(label) AS name,max(detail) AS project_name,max(status) AS state,max(ended) AS finished,
   count(*) FILTER(WHERE confirmed>0) AS contributors,count(audit_id) AS checks,sum(amount) AS spend,
   count(*) FILTER(WHERE partial AND amount IS NOT NULL) AS partials,
   count(audit_id) FILTER(WHERE amount IS NULL) AS unavailable,
   count(*) FILTER(WHERE estimated) AS estimates,
   coalesce(sum(confirmed),0) AS confirmations,coalesce(sum(reviewed),0) AS decisions,
   coalesce(sum(review),0) AS waiting,coalesce(sum(evidence),0) AS needs
 FROM (VALUES(true),(false)) windows(current_period) LEFT JOIN priced USING(current_period)
 CROSS JOIN LATERAL (VALUES
   ('period',CASE WHEN current_period THEN 'current' ELSE 'previous' END,'','','',NULL::timestamptz),
   ('project',project_id,project_name,'','',NULL),
   ('type',profile_name,profile_name,'','',NULL),
   ('check',audit_id,profile_name,project_name,state,finished_at)
 ) dims(dimension,key,label,detail,status,ended)
 WHERE dimension='period' OR (current_period AND audit_id IS NOT NULL AND (
   dimension IN ('type','project') OR ($5='check' AND CASE $7::text
    WHEN 'type' THEN profile_name=$8 WHEN 'project' THEN project_id=$8
    WHEN 'open' THEN coalesce(review,0)+coalesce(evidence,0)>0
    WHEN 'confirmed' THEN confirmed>0 WHEN 'incomplete' THEN amount IS NULL OR partial ELSE true END)))
 GROUP BY dimension,key
), measured AS (
 SELECT *,jsonb_build_object('contributors',contributors,'checks',checks,'amount',trim_scale(spend)::text,
   'partial',partials,'unavailable',unavailable,'estimated',estimates,
   'confirmed',confirmations,'reviewed',decisions,'review',waiting,'evidence',needs) AS totals
 FROM grouped
), breakdown AS (
 SELECT *,jsonb_build_object('key',key,'name',name,'projectName',project_name,
  'state',state,'finishedAt',finished,'totals',totals) AS item
 FROM measured WHERE dimension<>'period'
), summary AS (
 SELECT jsonb_build_object('current',(SELECT totals FROM measured WHERE dimension='period' AND key='current'),
  'previous',(SELECT totals FROM measured WHERE dimension='period' AND key='previous'),
  'unattributed',(SELECT count(*) FROM canonical c WHERE c.audit_id IS NULL AND c.state<>'info' AND EXISTS(
    SELECT 1 FROM project_finding_audits m JOIN finished f USING(audit_id,project_id)
    WHERE m.finding_id=c.finding_id AND m.project_id=c.project_id AND f.current_period)),
  'types',coalesce((SELECT jsonb_agg(t.item ORDER BY t.spend DESC NULLS LAST,t.key)
    FROM (SELECT * FROM breakdown WHERE dimension='type' ORDER BY spend DESC NULLS LAST,key LIMIT 8) t),'[]'),
  'byProject',coalesce((SELECT jsonb_agg(p.item ORDER BY p.spend DESC NULLS LAST,p.key)
    FROM (SELECT * FROM breakdown WHERE dimension='project' ORDER BY spend DESC NULLS LAST,key LIMIT 8) p),'[]')
 ) AS data
), ranked AS (
 SELECT item,encode(sha256(convert_to(key,'UTF8')),'hex') AS tie,
  coalesce(CASE $6::text WHEN 'latest' THEN extract(epoch FROM finished)
   WHEN 'mean' THEN CASE WHEN partials+unavailable=0 THEN spend/nullif(checks,0) END
   WHEN 'pending' THEN waiting+needs
   WHEN 'count' THEN checks WHEN 'confirmed' THEN confirmations
   WHEN 'coverage' THEN decisions/nullif(decisions+waiting+needs,0)
   WHEN 'unit' THEN CASE WHEN partials+unavailable=0 THEN spend/nullif(confirmations,0) END
   ELSE spend END,-1) AS score
 FROM breakdown WHERE dimension=$5
)` + analyticsPageSQL
