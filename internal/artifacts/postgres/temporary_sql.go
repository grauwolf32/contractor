package postgres

// Bound the index page before any join or lock, including locked or invalid
// neighbors. The cursor is only a fairness hint. Closure itself is durable.
const closedTemporarySQL = `
WITH page AS MATERIALIZED (
 SELECT closed_at,scope_id,namespace,name,revision
 FROM artifact_binding_revisions
 WHERE closed_at IS NOT NULL AND (closed_at,scope_id,namespace,name)>($1,$2,$3,$4)
 ORDER BY closed_at,scope_id,namespace,name LIMIT $5
), ready AS MATERIALIZED (
 SELECT r.scope_id,r.namespace,r.name,r.revision,r.version_id,blob.size_bytes
 FROM page p
 JOIN artifact_scopes s ON s.scope_kind='run' AND s.scope_id=p.scope_id
 JOIN artifact_bindings b ON b.scope_kind='run' AND b.scope_id=p.scope_id
  AND b.namespace=p.namespace AND b.name=p.name AND b.current_revision=p.revision
 JOIN artifact_binding_revisions r ON r.scope_kind='run' AND r.scope_id=p.scope_id
  AND r.namespace=p.namespace AND r.name=p.name AND r.revision=p.revision
 JOIN artifact_versions v ON v.version_id=r.version_id
 JOIN artifact_blobs blob ON blob.sha256=v.blob_sha256
 WHERE b.frozen AND b.retained_revisions=1 AND r.temporary
   AND r.closed_at=p.closed_at AND r.hold_count=0
 ORDER BY r.scope_id,r.namespace,r.name
 FOR KEY SHARE OF s SKIP LOCKED FOR UPDATE OF b,r SKIP LOCKED
)
SELECT p.closed_at,p.scope_id,p.namespace,p.name,p.revision,
       coalesce(r.version_id,''),coalesce(r.size_bytes,0)
FROM page p LEFT JOIN ready r USING(scope_id,namespace,name,revision)
ORDER BY p.closed_at,p.scope_id,p.namespace,p.name`

// Binding deletion first rechecks the exact closed current and records the
// retired identity. The normal history guard then checks each revision.
const retireTemporarySQL = `
DELETE FROM artifact_bindings b
USING unnest($1::text[],$2::text[],$3::text[],$4::text[]) k(scope_id,namespace,name,revision)
WHERE b.scope_kind='run' AND (b.scope_id,b.namespace,b.name,b.current_revision)=
 (k.scope_id,k.namespace,k.name,k.revision) AND b.frozen AND b.retained_revisions=1`

const removeTemporarySQL = `
DELETE FROM artifact_binding_revisions r
USING unnest($1::text[],$2::text[],$3::text[],$4::text[]) k(scope_id,namespace,name,revision)
WHERE r.scope_kind='run' AND (r.scope_id,r.namespace,r.name,r.revision)=
 (k.scope_id,k.namespace,k.name,k.revision) AND r.temporary AND r.closed_at IS NOT NULL AND r.hold_count=0`
