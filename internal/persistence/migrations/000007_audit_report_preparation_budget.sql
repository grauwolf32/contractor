-- Initialize the existing cursor from frozen page bindings, including abandoned
-- builds. No payload reads or new accounting table: over-budget histories need
-- only 4097 rows to prove exhaustion. Smaller histories are counted exactly.
WITH usage AS (
 SELECT a.audit_id, count(p.name) AS pages,
        greatest(coalesce(sum(p.retained_bytes),0), (a.report_progress->>'bytes')::bigint) AS bytes,
        greatest(count(DISTINCT split_part(p.name,'-page-',1))-1,0) AS rebuilds
 FROM audits AS a
 LEFT JOIN LATERAL (
   SELECT b.name,b.retained_bytes FROM artifact_bindings AS b
   WHERE b.scope_kind='project' AND b.scope_id=a.project_id
     AND b.namespace='audit-'||encode(sha256(
       convert_to('contractor.audit.identity.v1','UTF8')||decode('00','hex')||
       convert_to('audit','UTF8')||decode('00','hex')||convert_to(a.audit_id,'UTF8')), 'hex')
     AND b.name COLLATE "C">='report-a' COLLATE "C"
     AND b.name COLLATE "C"<'report-a~' COLLATE "C"
     AND b.name ~ '^report-a[1-9][0-9]*-p[1-9][0-9]*-page-[0-9]{6}\.json$'
   ORDER BY b.name COLLATE "C" LIMIT 4097
 ) AS p ON true
 WHERE a.report_progress IS NOT NULL
 GROUP BY a.audit_id
)
UPDATE audits AS a
 SET report_progress=a.report_progress||jsonb_build_object(
   'totalPages',usage.pages,'totalBytes',usage.bytes,'rebuilds',usage.rebuilds)
 FROM usage WHERE usage.audit_id=a.audit_id;
