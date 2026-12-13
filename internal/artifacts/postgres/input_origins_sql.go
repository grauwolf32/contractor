package postgres

// InputOriginsSQL is a correlated metadata projection for a selected Run
// (selected.run_id, selected.audit_id). Read at most $3 input forks, including
// native set members. An ordinary retained Audit input has one fixed Project
// retention edge. Do not follow arbitrary parents or the current binding.
// The optional frozen output is the direct copy cited by retained evidence.
// Only the exact version's timestamp can establish strict revision order.
const InputOriginsSQL = `
SELECT json_agg(json_build_object(
 'original', json_build_object('scope_kind',v.scope_kind,'scope_id',v.scope_id,
   'ref',json_build_object('namespace',v.namespace,'name',v.name,'revision',v.revision),
   'media_type',version.media_type,'size_bytes',blob.size_bytes,
   'digest','sha256:' || encode(blob.sha256,'hex')),
 'created_us',(extract(epoch FROM v.created_at)*1000000)::bigint,
 'assigned',CASE WHEN parent.target_revision IS NOT NULL THEN
   json_build_object('namespace',i.source_namespace,'name',i.source_name,'revision',i.source_revision)
 END,
 'local',json_build_object('namespace',i.target_namespace,'name',i.target_name,'revision',i.target_revision),
 'copy',CASE WHEN retained.target_name IS NOT NULL THEN
   json_build_object('namespace',retained.target_namespace,'name',retained.target_name,'revision',retained.target_revision)
 END) ORDER BY i.target_namespace,i.target_name,i.target_revision)
FROM (
 SELECT * FROM artifact_lineage
 WHERE target_scope_kind='run' AND target_scope_id=selected.run_id
   AND target_namespace IN ('inputs','material-inputs')
 ORDER BY target_namespace,target_name,target_revision LIMIT $3
) i
LEFT JOIN artifact_lineage parent
 ON i.source_scope_kind='audit' AND i.source_scope_id=selected.audit_id
 AND parent.target_scope_kind=i.source_scope_kind AND parent.target_scope_id=i.source_scope_id
 AND parent.target_namespace=i.source_namespace AND parent.target_name=i.source_name
 AND parent.target_revision=i.source_revision AND parent.lineage_kind='audit_input'
JOIN artifact_binding_revisions v
 ON v.scope_kind=coalesce(parent.source_scope_kind,i.source_scope_kind)
 AND v.scope_id=coalesce(parent.source_scope_id,i.source_scope_id)
 AND v.namespace=coalesce(parent.source_namespace,i.source_namespace)
 AND v.name=coalesce(parent.source_name,i.source_name)
 AND v.revision=coalesce(parent.source_revision,i.source_revision)
JOIN artifact_versions version ON version.version_id=v.version_id
JOIN artifact_blobs blob ON blob.sha256=version.blob_sha256
LEFT JOIN LATERAL (
 SELECT min(target_namespace) AS target_namespace,min(target_name) AS target_name,
        min(target_revision) AS target_revision FROM (
 SELECT target_namespace,target_name,target_revision FROM artifact_lineage
 WHERE source_scope_kind='run' AND source_scope_id=i.target_scope_id
   AND source_namespace=i.target_namespace AND source_name=i.target_name
   AND source_revision=i.target_revision AND lineage_kind='audit_output'
   AND target_scope_kind='audit' AND target_scope_id=selected.audit_id
 LIMIT 2
 ) copies HAVING count(*)=1
) retained ON true
WHERE i.lineage_kind IN ('audit_input','input_fork') AND v.scope_kind IN ('project','user')`
