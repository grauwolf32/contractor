package postgres

// SQL statements for postgres_read_batch.go.

// readExactBatchSQL resolves exact revisions, passed as parallel arrays
// $1..$5, to their versions and blobs in request order, tagging each row with
// its 1-based request ordinal; a missing reference yields no row. Inline
// payloads are returned only when the combined blob size is within $6, and that
// total is returned on every row. Used by Repository.ReadExactBatch.
var readExactBatchSQL = `
SELECT input.ordinality, revision.revision, version.media_type,
       blob.backend, blob.object_key,
       CASE WHEN sum(blob.size_bytes) OVER () <= $6 THEN blob.payload END,
       blob.sha256, blob.size_bytes, binding.created_at, revision.created_at,
       sum(blob.size_bytes) OVER (), ` + gitSourceProjection + `
  FROM unnest($1::text[], $2::text[], $3::text[], $4::text[], $5::text[])
       WITH ORDINALITY AS input(scope_kind, scope_id, namespace, name, revision, ordinality)
  JOIN artifact_binding_revisions AS revision
    ON revision.closed_at IS NULL AND revision.scope_kind = input.scope_kind AND revision.scope_id = input.scope_id
   AND revision.namespace = input.namespace AND revision.name = input.name
   AND revision.revision = input.revision
  JOIN artifact_bindings AS binding
    ON binding.scope_kind = revision.scope_kind AND binding.scope_id = revision.scope_id
   AND binding.namespace = revision.namespace AND binding.name = revision.name
  JOIN artifact_versions AS version ON version.version_id = revision.version_id
  JOIN artifact_blobs AS blob ON blob.sha256 = version.blob_sha256
 ORDER BY input.ordinality`

// describeBindingsSQL resolves current or exact revisions of the bindings of scope
// ($1, $2), passed as parallel arrays, to their media type, size and digest in
// request order, tagging each row with its 1-based request ordinal; a missing
// reference yields no row. It reads no payload. Used by
// Repository.ResolveBindings and Repository.DescribeExact.
var describeBindingsSQL = `
SELECT input.ordinality, revision.revision, version.media_type, blob.size_bytes,
       'sha256:' || encode(blob.sha256, 'hex')
  FROM unnest($3::text[], $4::text[], $5::text[])
       WITH ORDINALITY AS input(namespace, name, revision, ordinality)
  JOIN artifact_bindings AS binding
    ON binding.scope_kind = $1 AND binding.scope_id = $2
   AND binding.namespace = input.namespace AND binding.name = input.name
  JOIN artifact_binding_revisions AS revision
    ON revision.closed_at IS NULL AND revision.scope_kind = binding.scope_kind AND revision.scope_id = binding.scope_id
   AND revision.namespace = binding.namespace AND revision.name = binding.name
   AND revision.revision = COALESCE(input.revision, binding.current_revision)
  JOIN artifact_versions AS version ON version.version_id = revision.version_id
  JOIN artifact_blobs AS blob ON blob.sha256 = version.blob_sha256
 ORDER BY input.ordinality`

// lockRevisionsSQL locks in caller order, including repeated aliases.
// The ordinal identifies the first gap without another round trip.
const lockRevisionsSQL = `
SELECT input.ordinality
FROM unnest($3::text[], $4::text[], $5::text[])
    WITH ORDINALITY AS input(namespace, name, revision, ordinality)
JOIN artifact_binding_revisions AS revision
  ON revision.closed_at IS NULL AND revision.scope_kind = $1 AND revision.scope_id = $2
 AND revision.namespace = input.namespace AND revision.name = input.name
 AND revision.revision = input.revision
ORDER BY input.ordinality
FOR KEY SHARE OF revision`
