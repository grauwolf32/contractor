package pgstore

const reviewAnalyticsSQL = analyticsBaseSQL + `,
-- Include today through the signed cutoff. Shift both ends together for
-- comparisons, leaving the shared finished-Check cohort on complete days.
periods AS (
 SELECT n,stop+interval '24 hours'-(n+1)*span AS lower_at,at-n*span AS upper_at
 FROM bounds CROSS JOIN generate_series(0,1) n
), issues AS (
 SELECT c.*, b.at-created_at AS age,
   state IN ('review','needs-evidence') AS pending,
   state<>'info' AND created_at BETWEEN lower_at AND upper_at AS incoming,
   decided BETWEEN lower_at AND upper_at AS closed,
   extract(epoch FROM decided-created_at) AS delay,
   suggested IN ('critical','high','medium','low','informational') AND state='confirmed' AS paired,
   f.current_period AS cohort,
   CASE WHEN b.at-created_at<interval '24 hours' THEN 'day'
        WHEN b.at-created_at<interval '72 hours' THEN 'three'
        WHEN b.at-created_at<interval '168 hours' THEN 'week'
        WHEN b.at-created_at<interval '336 hours' THEN 'two'
        ELSE 'older' END AS bucket
 FROM canonical c CROSS JOIN bounds b CROSS JOIN (SELECT * FROM periods WHERE n=0) current_window
 LEFT JOIN (SELECT audit_id,current_period FROM finished) f USING(audit_id)
), totals AS (
 SELECT n,jsonb_build_object(
   'incoming',count(*) FILTER(WHERE state<>'info' AND created_at BETWEEN lower_at AND upper_at),
   'confirmed',count(*) FILTER(WHERE state='confirmed' AND decided BETWEEN lower_at AND upper_at),
   'rejected',count(*) FILTER(WHERE state='rejected' AND decided BETWEEN lower_at AND upper_at),
   'duplicate',count(*) FILTER(WHERE state='duplicate' AND decided BETWEEN lower_at AND upper_at),
   'timed',count(*) FILTER(WHERE delay>=0 AND decided BETWEEN lower_at AND upper_at),
   'medianSeconds',percentile_cont(0.5) WITHIN GROUP (ORDER BY delay) FILTER(WHERE delay>=0 AND decided BETWEEN lower_at AND upper_at)
 ) AS data
 FROM periods LEFT JOIN issues ON true GROUP BY n
), flow AS (
 SELECT (created_at AT TIME ZONE 'UTC')::date AS d,1 AS added,0 AS reviewed FROM issues WHERE incoming
 UNION ALL SELECT (decided AT TIME ZONE 'UTC')::date,0,1 FROM issues WHERE closed
), daily AS (
 SELECT d AS date,coalesce(sum(added),0) AS incoming,coalesce(sum(reviewed),0) AS reviewed
 FROM (SELECT (stop AT TIME ZONE 'UTC')::date-i AS d FROM bounds CROSS JOIN generate_series(0,$4::int-1) i) days
 LEFT JOIN flow USING(d) GROUP BY d
), matrix AS (
 SELECT suggested,analyst,count(*) AS count FROM issues WHERE closed AND paired GROUP BY suggested,analyst
), buckets AS (
 SELECT bucket AS key,bucket AS name,count(*) FILTER(WHERE state='review') AS review,
   count(*) FILTER(WHERE state='needs-evidence') AS evidence FROM issues WHERE pending GROUP BY bucket
), backlog AS (
 SELECT project_id AS key,project_name AS name,count(*) FILTER(WHERE state='review') AS review,
   count(*) FILTER(WHERE state='needs-evidence') AS evidence FROM issues WHERE pending GROUP BY project_id,project_name
 ORDER BY count(*) DESC,project_id LIMIT 8
), summary AS (
 SELECT jsonb_build_object(
  'current',(SELECT data FROM totals WHERE n=0),'previous',(SELECT data FROM totals WHERE n=1),
  'daily',(SELECT jsonb_agg(daily ORDER BY date) FROM daily),
  'matrix',coalesce((SELECT jsonb_agg(matrix ORDER BY suggested,analyst) FROM matrix),'[]'),
  'ages',coalesce((SELECT jsonb_agg(buckets) FROM buckets),'[]'),
  'backlog',coalesce((SELECT jsonb_agg(backlog ORDER BY review+evidence DESC,key) FROM backlog),'[]'),
  'review',count(*) FILTER(WHERE state='review'),'evidence',count(*) FILTER(WHERE state='needs-evidence'),
  'aged',count(*) FILTER(WHERE pending AND age>=interval '168 hours'),
  'priority',count(*) FILTER(WHERE pending AND suggested IN ('critical','high')),
  'cohortOpen',count(*) FILTER(WHERE pending AND cohort)
 ) AS data FROM issues
), ranked AS (
 SELECT jsonb_build_object('id',finding_id,'projectId',project_id,'projectName',project_name,'title',left(title,4096),
   'state',state,'suggested',suggested,'analyst',analyst,'createdAt',created_at,'decidedAt',decided) AS item,
   encode(sha256(convert_to(project_id||'/'||finding_id,'UTF8')),'hex') AS tie,
   CASE $6::text WHEN 'oldest' THEN -extract(epoch FROM created_at)
    WHEN 'latest' THEN coalesce(extract(epoch FROM decided),-1)
    WHEN 'delay' THEN coalesce(delay,-1)
    WHEN 'severity' THEN coalesce(array_position(ARRAY['informational','low','medium','high','critical'],suggested),0)
    ELSE extract(epoch FROM created_at) END AS score
 FROM issues WHERE $7::text='' AND CASE $5::text
    WHEN 'open' THEN pending WHEN 'incoming' THEN incoming WHEN 'decisions' THEN closed
    WHEN 'all' THEN incoming OR closed OR pending
    WHEN 'binary' THEN closed AND state<>'duplicate'
    WHEN 'timed' THEN closed AND delay>=0
    WHEN 'changed' THEN closed AND paired AND suggested<>analyst
    WHEN 'cell' THEN closed AND paired AND suggested||':'||analyst=$8
    WHEN 'day' THEN (incoming AND (created_at AT TIME ZONE 'UTC')::date::text=$8)
      OR (closed AND (decided AT TIME ZONE 'UTC')::date::text=$8)
    WHEN 'age' THEN pending AND bucket=$8 WHEN 'project' THEN pending AND project_id=$8
    WHEN 'priority' THEN pending AND suggested IN ('critical','high')
    WHEN 'cohort' THEN pending AND cohort
    WHEN 'evidence' THEN state='needs-evidence' WHEN 'review' THEN state='review'
    ELSE closed AND state=$5 END
)` + analyticsPageSQL
