package postgres

import artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"

// Stage only filesystem objects selected by a pending conversion. The
// migration checks membership, bounds and digest for both storage backends.
const migrationReportPagesSQL = `
SELECT b.sha256, b.object_key, b.size_bytes
  FROM artifact_blobs b
 WHERE b.backend='filesystem' AND b.sha256 > $1 AND b.size_bytes <= 8388608
   AND EXISTS (
       SELECT 1 FROM artifact_versions v
       JOIN artifact_binding_revisions r USING(version_id)
       WHERE v.blob_sha256=b.sha256 AND r.scope_kind='project'
       AND r.namespace ~ '^audit-[0-9a-f]{64}$'
       AND r.name ~ '^report-a[1-9][0-9]*-p[1-9][0-9]*-page-[0-9]{6}[.]json$')
 ORDER BY b.sha256 LIMIT 32`

// Only immutable history documents move into typed source facts. The
// underlying conclusion and evidence blobs remain Project materials.
const migrationFindingHistorySQL = `
SELECT b.sha256, b.object_key, b.size_bytes
  FROM artifact_blobs b
 WHERE b.backend='filesystem' AND b.sha256 > $1 AND b.size_bytes <= 1048576
   AND EXISTS (
       SELECT 1 FROM artifact_versions v
       JOIN artifact_binding_revisions r USING(version_id)
       WHERE v.blob_sha256=b.sha256 AND r.scope_kind='project'
       AND r.namespace='` + artifactpolicy.FindingHistoryNamespace + `')
 ORDER BY b.sha256 LIMIT 32`

// Verify only documents that would change owners. The SQL conversion applies
// tighter per-part limits before decoding an individual export group.
const migrationAuditDocumentsSQL = `
SELECT b.sha256, b.object_key, b.size_bytes
  FROM artifact_blobs b
 WHERE b.backend='filesystem' AND b.sha256 > $1 AND b.size_bytes BETWEEN 1 AND 67108864
   AND EXISTS (
       SELECT 1 FROM artifact_versions v
       JOIN artifact_binding_revisions r USING(version_id)
       WHERE v.blob_sha256=b.sha256 AND r.scope_kind='project'
       AND r.namespace ~ '^audit-[0-9a-f]{64}$'
       AND (r.name LIKE 'report-a%-p%-report.%' OR r.name LIKE 'finding-export%'))
 ORDER BY b.sha256 LIMIT 32`
