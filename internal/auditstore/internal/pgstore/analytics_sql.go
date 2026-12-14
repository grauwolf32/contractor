package pgstore

// Each view is one statement. The same canonical issue, visibility and
// original attribution rules feed both dashboards and the linked open queue.
// $1 owner, $2 project, $3 cutoff, $4 days, $5 grouping, $6 sort,
// $7 facet, $8 key, $9 score, $10 tie, $11 page plus one.
const analyticsBaseSQL = `
WITH bounds AS (
 SELECT $3::timestamptz AS at, date_trunc('day',$3::timestamptz,'UTC') AS stop,
        $4::int * interval '24 hours' AS span
), periods AS (
 SELECT n,stop+interval '24 hours'-(n+1)*span AS lower_at,at-n*span AS upper_at
 FROM bounds CROSS JOIN generate_series(0,1) n
), visible AS (
 SELECT project_id,name FROM projects
 WHERE owner_id=$1 AND kind='project' AND lifecycle_state='active'
 AND NOT contractor_managed_eval_project(owner_id,project_id)
), choices AS (
 SELECT project_id AS "projectId",name FROM visible
 ORDER BY (project_id=$2) DESC,name,project_id LIMIT 201
), finished AS (
 SELECT a.audit_id,a.project_id,p.name AS project_name,a.profile_name,
        a.state,a.finished_at,a.llm_cost AS cost,a.outstanding_run_count,
        b.n=0 AS current_period
 FROM audits a JOIN visible p USING(project_id)
 JOIN periods b ON a.finished_at BETWEEN b.lower_at AND b.upper_at
 WHERE a.owner_id=$1 AND ($2='' OR a.project_id=$2)
 AND a.state IN ('completed','cancelled','failed')
 AND NOT contractor_eval_labels(coalesce(a.baseline_snapshot->'labels',a.input_selection->'labels'))
), canonical AS (
 SELECT f.project_id,p.name AS project_name,f.finding_id,f.title,f.created_at,
        f.severity_suggestion AS suggested,coalesce(f.analyst_severity,'') AS analyst,
        CASE WHEN f.state IS NULL OR f.state='proposed'
          THEN CASE WHEN f.severity_suggestion='informational' THEN 'info' ELSE 'review' END
          ELSE f.state END AS state,
        CASE WHEN f.state IN ('confirmed','rejected','duplicate') THEN f.assessed_at END AS decided,
        origin.audit_id
 FROM project_findings f JOIN visible p USING(project_id)
 LEFT JOIN LATERAL (
   SELECT r.audit_id FROM project_finding_sources s
   JOIN finding_proposal_receipts r USING(receipt_id,project_id)
   WHERE s.receipt_id=f.first_receipt_id AND s.finding_id=f.finding_id
     AND s.project_id=f.project_id AND s.eval_context IS NULL AND r.owner_id=$1
 ) first_source ON true
 LEFT JOIN LATERAL (
   SELECT min(h.audit_id) AS only_id FROM finding_proposal_audit_holds h
   JOIN project_finding_sources s USING(receipt_id,project_id)
   WHERE s.receipt_id=f.first_receipt_id AND s.project_id=f.project_id
     AND s.finding_id=f.finding_id AND s.eval_context IS NULL AND first_source.audit_id IS NULL
   HAVING count(*)=1
 ) legacy ON true
 LEFT JOIN project_finding_audits origin ON origin.project_id=f.project_id
   AND origin.finding_id=f.finding_id AND origin.audit_id=coalesce(first_source.audit_id,legacy.only_id)
 WHERE f.owner_id=$1 AND ($2='' OR f.project_id=$2) AND f.created_at<=$3
 AND EXISTS (SELECT 1 FROM project_finding_sources s WHERE s.project_id=f.project_id
    AND s.finding_id=f.finding_id AND s.eval_context IS NULL)
)`

// Keep the numeric key numeric until after comparison and sorting. A
// fixed-size tie keeps signed cursors bounded even with long resource IDs.
const analyticsPageSQL = `, page AS (
 SELECT * FROM ranked
 WHERE $9::text='' OR (score,tie) < (nullif($9,'')::numeric,$10::text)
 ORDER BY score DESC,tie DESC LIMIT $11
)
SELECT jsonb_build_object(
 'asOf',$3::timestamptz,
 'projects',coalesce((SELECT jsonb_agg(c) FROM (SELECT * FROM choices LIMIT 200) c),'[]'),
 'moreProjects',(SELECT count(*)>200 FROM choices),
 'selected',(SELECT count(*) FROM ranked),
 'items',coalesce((SELECT jsonb_agg(item ORDER BY score DESC,tie DESC) FROM page),'[]')
) || summary.data,coalesce((SELECT score::text FROM page ORDER BY page.score,page.tie LIMIT 1 OFFSET 1),''),
 coalesce((SELECT tie FROM page ORDER BY page.score,page.tie LIMIT 1 OFFSET 1),'')
FROM summary`
