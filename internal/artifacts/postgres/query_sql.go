package postgres

import (
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
)

// SQL statements for postgres_query.go.

// listLineageSQL returns one page of artifact_lineage edges in which exact
// revision $1..$5 is the source or the target, newest first, optionally
// excluding lineage kind $6. $7..$10 are the keyset cursor (created_at,
// target_revision, source_revision, lineage_kind); a NULL $7 starts the first
// page. Used by Repository.ListLineage.
var listLineageSQL = `
SELECT lineage.lineage_kind,
       lineage.source_scope_kind, lineage.source_scope_id,
       lineage.source_namespace, lineage.source_name, lineage.source_revision,
       lineage.target_scope_kind, lineage.target_scope_id,
       lineage.target_namespace, lineage.target_name, lineage.target_revision,
       lineage.created_at
FROM artifact_lineage AS lineage
WHERE ((
      lineage.source_scope_kind = $1 AND lineage.source_scope_id = $2
      AND lineage.source_namespace = $3 AND lineage.source_name = $4 AND lineage.source_revision = $5
    ) OR (
      lineage.target_scope_kind = $1 AND lineage.target_scope_id = $2
      AND lineage.target_namespace = $3 AND lineage.target_name = $4 AND lineage.target_revision = $5
    ))
  AND ($6::text = '' OR lineage.lineage_kind <> $6)
  AND ($7::timestamptz IS NULL OR (
    lineage.created_at, lineage.target_revision, lineage.source_revision, lineage.lineage_kind
  ) < ($7, $8, $9, $10))
ORDER BY lineage.created_at DESC, lineage.target_revision DESC,
         lineage.source_revision DESC, lineage.lineage_kind DESC
LIMIT $11`

// fullMetadataSQL shares the complete version, binding and provenance projection
// between single and batched reads. Both use the same metadata scan destinations.
const fullMetadataSQL = `revision.revision, version.media_type, blob.size_bytes,
       'sha256:' || encode(blob.sha256, 'hex'), version.version_id,
       revision.revision = binding.current_revision, binding.frozen, binding.created_at, revision.created_at, scope.created_at, blob.created_at, version.created_at, binding.updated_at, ` + gitSourceProjection + `
FROM artifact_bindings AS binding
JOIN artifact_scopes AS scope ON scope.scope_kind = binding.scope_kind AND scope.scope_id = binding.scope_id
JOIN artifact_binding_revisions AS revision
  ON revision.closed_at IS NULL AND revision.scope_kind = binding.scope_kind
 AND revision.scope_id = binding.scope_id
 AND revision.namespace = binding.namespace
 AND revision.name = binding.name
JOIN artifact_versions AS version ON version.version_id = revision.version_id
JOIN artifact_blobs AS blob ON blob.sha256 = version.blob_sha256
`

// metadataSQL returns the metadata of one revision of binding $3/$4 in scope
// ($1, $2): the binding's current revision when $5 is NULL, revision $5
// otherwise. A row holds the revision, its media type, size, digest and private
// immutable version identity,
// whether it is the current revision, the binding's frozen flag, the
// revision's creation time and the version's Git source; no row means the
// binding or revision does not exist. Used by Repository.Metadata.
const metadataSQL = `SELECT ` + fullMetadataSQL + `
WHERE binding.scope_kind = $1 AND binding.scope_id = $2
  AND binding.namespace = $3 AND binding.name = $4
  AND (($5::text IS NULL AND revision.revision = binding.current_revision)
       OR ($5::text IS NOT NULL AND revision.revision = $5))`

// exactMetadataSQL returns only existing exact revisions. Ordinality preserves
// duplicate inputs and identifies absent positions within a bounded scope.
const exactMetadataSQL = `SELECT input.ordinality, ` + fullMetadataSQL + `
JOIN unnest($3::text[], $4::text[], $5::text[])
    WITH ORDINALITY AS input(namespace, name, revision, ordinality)
  ON binding.namespace = input.namespace AND binding.name = input.name
 AND revision.revision = input.revision
WHERE binding.scope_kind = $1 AND binding.scope_id = $2
ORDER BY input.ordinality`

// metadataPageColumnsSQL is the common scanMetadata projection after the
// binding identity. Only the current-revision flag differs for history pages.
func metadataPageColumnsSQL(current string) string {
	return `version.media_type, blob.size_bytes, ` + current + `, binding.frozen, binding.created_at, revision.created_at, scope.created_at, blob.created_at, version.created_at, binding.updated_at, ` + gitSourceProjection
}

// currentMetadataJoinsSQL hydrates the current revision of binding, whether
// it comes from artifact_bindings or a bounded prefix-selection CTE.
const currentMetadataJoinsSQL = `
JOIN artifact_scopes AS scope ON scope.scope_kind = binding.scope_kind AND scope.scope_id = binding.scope_id
JOIN artifact_binding_revisions AS revision
  ON revision.closed_at IS NULL AND revision.scope_kind = binding.scope_kind
 AND revision.scope_id = binding.scope_id
 AND revision.namespace = binding.namespace
 AND revision.name = binding.name
 AND revision.revision = binding.current_revision
JOIN artifact_versions AS version ON version.version_id = revision.version_id
JOIN artifact_blobs AS blob ON blob.sha256 = version.blob_sha256
`

// Only projection and hydration are shared. Each listing below keeps the exact
// predicates and argument positions that make its partial index usable.
var currentMetadataPageSQL = `
SELECT binding.namespace, binding.name, revision.revision,
       ` + metadataPageColumnsSQL("true") + `
FROM artifact_bindings AS binding` + currentMetadataJoinsSQL

// listMetadataSQL returns one keyset page of the current bindings of scope
// ($1, $2) with their current revision metadata, in namespace and name order:
// only namespace $3 when it is not NULL, without namespace $4 when it is not
// NULL, without the namespaces starting with $5 when it is not empty, after
// the key ($6, $7) when $6 is not empty, without the hidden namespace $9 when
// it is not empty, at most $8 rows. Used by Repository.ListMetadata.
var listMetadataSQL = currentMetadataPageSQL + `
WHERE binding.scope_kind = $1 AND binding.scope_id = $2
  AND ($3::text IS NULL OR binding.namespace = $3)
  AND ($4::text IS NULL OR binding.namespace <> $4)
  AND ($5::text = '' OR left(binding.namespace, length($5)) <> $5)
  AND ($6::text = '' OR (binding.namespace, binding.name) > ($6, $7))
  AND ($9::text = '' OR binding.namespace <> $9)
  AND ($10::text = '' OR left(binding.namespace, length($10)) <> $10)
ORDER BY binding.namespace, binding.name
LIMIT $8`

// listProjectMetadataSQL is listMetadataSQL for the generic listing of
// ProjectScope $1, which hides the Server-reserved audit- namespaces
// (ART-R26): only namespace $2 when it is not NULL, without namespace $3 when
// it is not NULL, after the key ($4, $5) when $4 is not empty, without the
// hidden namespace $7 when it is not empty, at most $6 rows. Its literal scope
// kind and namespace predicate repeat the predicate of
// artifact_bindings_project_listing_idx, so PostgreSQL scans that index of
// exactly the listable Project bindings and a page never reads an
// Audit-managed binding (ART-R115); a test pins that literal prefix to
// artifactpolicy.AuditManagedProjectNamespacePrefix. Used by
// Repository.ListMetadata.
var listProjectMetadataSQL = `
WITH selected AS MATERIALIZED (
SELECT * FROM artifact_bindings AS binding
WHERE binding.scope_kind = 'project' AND binding.scope_id = $1
  AND binding.namespace NOT LIKE 'audit-%'
  AND ($2::text IS NULL OR binding.namespace = $2)
  AND ($3::text IS NULL OR binding.namespace <> $3)
  AND ($4::text = '' OR (binding.namespace, binding.name) > ($4, $5))
  AND ($7::text = '' OR binding.namespace <> $7)
ORDER BY binding.namespace, binding.name
LIMIT $6
)
SELECT binding.namespace,binding.name,revision.revision,` + metadataPageColumnsSQL("true") + `
FROM selected AS binding` + currentMetadataJoinsSQL + `
ORDER BY binding.namespace,binding.name`

// listProjectMaterialsSQL matches artifact_bindings_project_materials_idx:
// default material pages never scan archived or Audit-managed bindings.
var listProjectMaterialsSQL = `
WITH selected AS MATERIALIZED (
SELECT * FROM artifact_bindings AS binding
WHERE binding.scope_kind = 'project' AND binding.scope_id = $1
  AND binding.namespace NOT LIKE 'audit-%'
  AND binding.namespace NOT LIKE 'historical-%'
  AND ($2::text IS NULL OR binding.namespace = $2)
  AND ($3::text IS NULL OR binding.namespace <> $3)
  AND ($4::text = '' OR (binding.namespace, binding.name) > ($4, $5))
  AND ($7::text = '' OR binding.namespace <> $7)
ORDER BY binding.namespace, binding.name
LIMIT $6
)
SELECT binding.namespace,binding.name,revision.revision,` + metadataPageColumnsSQL("true") + `
FROM selected AS binding` + currentMetadataJoinsSQL + `
ORDER BY binding.namespace,binding.name`

// listVersionsSQL returns one page of the revisions of binding $3/$4 in scope
// ($1, $2), newest first, each with its namespace and name and the metadata
// metadataSQL returns, except the digest and private content identity. ($5, $6) is the (created_at,
// revision) keyset cursor of the previous page; a NULL $5 starts at the first
// page. At most $7 rows. Used by Repository.ListVersions.
var listVersionsSQL = `
SELECT revision.namespace, revision.name, revision.revision,
       ` + metadataPageColumnsSQL("revision.revision = binding.current_revision") + `
FROM artifact_binding_revisions AS revision
JOIN artifact_bindings AS binding
  ON binding.scope_kind = revision.scope_kind
 AND binding.scope_id = revision.scope_id
 AND binding.namespace = revision.namespace
 AND binding.name = revision.name
JOIN artifact_scopes AS scope ON scope.scope_kind = binding.scope_kind AND scope.scope_id = binding.scope_id
JOIN artifact_versions AS version ON version.version_id = revision.version_id
JOIN artifact_blobs AS blob ON blob.sha256 = version.blob_sha256
WHERE revision.closed_at IS NULL AND revision.scope_kind = $1 AND revision.scope_id = $2
  AND revision.namespace = $3 AND revision.name = $4
  AND ($5::timestamptz IS NULL OR (revision.created_at, revision.revision) < ($5, $6))
ORDER BY revision.created_at DESC, revision.revision DESC
LIMIT $7`

// listUserMetadataSQL uses the library-only partial index. Server-owned bindings
// and catalog packages do not enter the scan before LIMIT (ART-R119).
var listUserMetadataSQL = currentMetadataPageSQL + `
WHERE binding.scope_kind = 'user' AND binding.scope_id = $1
  AND binding.namespace <> '` + artifactpolicy.AuditStandardCatalogNamespace + `'
  AND ($2::text IS NULL OR binding.namespace = $2)
  AND ($3::text IS NULL OR binding.namespace <> $3)
  AND ($4::text = '' OR (binding.namespace, binding.name) > ($4, $5))
  AND ($7::text = '' OR binding.namespace <> $7)
ORDER BY binding.namespace, binding.name
LIMIT $6`
