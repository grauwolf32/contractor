package findingintake

// Digest the visible directory and its existing revision fences, without
// materializing an owner-wide list. The token detects drift, never grants access.
const assistantSnapshotSQL = reviewSummaryProjectsSQL + `
 SELECT coalesce(bit_xor(token),0)::text FROM (
   SELECT hash_record_extended(ROW(v.project_id,v.name,f.revision),1) AS token
   FROM visible v JOIN finding_correlation_fences f USING (project_id)
   UNION ALL
   SELECT hash_record_extended(ROW(a.audit_id,a.revision),2)
   FROM visible JOIN audits a USING (project_id)
   WHERE $3 AND a.owner_id=$1 AND a.state<>'deleting'
   AND NOT contractor_eval_labels(coalesce(a.baseline_snapshot->'labels',a.input_selection->'labels'))
 ) tokens`

// A Fact is an informational record, including analyst changes. Preserve
// already linked records in the directory so counts match the review summary.
const assistantFindingPageSQL = reviewSummaryProjectsSQL + `
 SELECT f.finding_id, f.project_id, left(visible.name,80), left(f.title,201),
        coalesce(f.state,'unassessed'), coalesce(nullif(coalesce(f.analyst_severity,f.severity_suggestion),''),'unknown')
 FROM visible JOIN project_findings f USING (project_id)
 WHERE f.owner_id=$1 AND (NOT $5 OR coalesce(f.analyst_severity,f.severity_suggestion)='informational')
 AND EXISTS (SELECT 1 FROM project_finding_sources s
   WHERE s.project_id=f.project_id AND s.finding_id=f.finding_id AND s.eval_context IS NULL)
 ORDER BY f.created_at DESC,f.finding_id COLLATE "C" DESC,f.project_id
 LIMIT $3 OFFSET $4`

// Page current identities before projecting the display text. No supporting
// documents, grounds, source materials or past versions enter a chat.
const assistantHypothesesPageSQL = reviewSummaryProjectsSQL + `
 , chosen AS MATERIALIZED (
 SELECT h.hypothesis_id,h.audit_id,h.current_revision,a.project_id,left(visible.name,80) AS project_name
 FROM visible JOIN audits a USING (project_id) JOIN audit_hypotheses h USING (audit_id)
 WHERE a.owner_id=$1 AND a.state<>'deleting'
   AND NOT contractor_eval_labels(coalesce(a.baseline_snapshot->'labels',a.input_selection->'labels'))
 ORDER BY h.hypothesis_id COLLATE "C" LIMIT $3 OFFSET $4
 )
 SELECT c.hypothesis_id,c.project_id,c.project_name,left(r.document->>'statement',201),
        c.audit_id,c.current_revision::text
 FROM chosen c JOIN audit_hypothesis_revisions r
 ON r.hypothesis_id=c.hypothesis_id AND r.audit_id=c.audit_id AND r.revision=c.current_revision
 ORDER BY c.hypothesis_id COLLATE "C"`

// Aggregate only the Projects in the requested window. Separate reductions
// prevent multiplication of records by the number of checks or sources.
const assistantBreakdownSQL = reviewSummaryProjectsSQL + `
 , chosen AS MATERIALIZED (
 SELECT * FROM visible ORDER BY project_id COLLATE "C" LIMIT $3 OFFSET $4
 ), hypotheses AS (
 SELECT project_id,sum(hypothesis_count) AS total FROM chosen JOIN audits a USING(project_id)
 WHERE a.owner_id=$1 AND a.state<>'deleting'
 AND NOT contractor_eval_labels(coalesce(a.baseline_snapshot->'labels',a.input_selection->'labels'))
 GROUP BY project_id
 ), findings AS (
 SELECT project_id,count(*) AS total,
 count(*) FILTER(WHERE coalesce(f.analyst_severity,f.severity_suggestion)='informational') AS facts,
 count(*) FILTER(WHERE f.state='duplicate') AS duplicates
 FROM chosen JOIN project_findings f USING(project_id)
 WHERE f.owner_id=$1 AND EXISTS (SELECT 1 FROM project_finding_sources s
 WHERE s.project_id=f.project_id AND s.finding_id=f.finding_id AND s.eval_context IS NULL)
 GROUP BY project_id
 )
 SELECT project_id,left(chosen.name,80),coalesce(h.total,0)::text,
        coalesce(f.total,0)::text,coalesce(f.facts,0)::text,coalesce(f.duplicates,0)::text
 FROM chosen LEFT JOIN hypotheses h USING(project_id) LEFT JOIN findings f USING(project_id)
 ORDER BY project_id COLLATE "C"`
