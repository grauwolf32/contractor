-- Private report assembly checkpoints. The Audit store removes them in bounded
-- batches ahead of the parent, including superseded and abandoned generations.
CREATE TABLE audit_report_pages (
    audit_id text NOT NULL REFERENCES audits(audit_id) ON DELETE CASCADE,
    audit_revision bigint NOT NULL CHECK (audit_revision > 0),
    project_revision bigint NOT NULL CHECK (project_revision > 0),
    ordinal integer NOT NULL CHECK (ordinal BETWEEN 0 AND 4095),
    payload bytea NOT NULL,
    size_bytes integer NOT NULL,
    sha256 bytea NOT NULL,
    PRIMARY KEY (audit_id, audit_revision, project_revision, ordinal),
    CONSTRAINT audit_report_pages_payload_check CHECK (
        size_bytes BETWEEN 1 AND 8388608 AND size_bytes = octet_length(payload)
        AND sha256 = sha256(payload)
    )
);
CREATE TRIGGER audit_report_pages_immutable BEFORE UPDATE ON audit_report_pages
    FOR EACH ROW EXECUTE FUNCTION contractor_protect_immutable_history();

-- The offline migrator supplies verified filesystem bytes on this session.
-- Empty on a fresh install and for inline-only stores. Fail on any missing
-- object, rather than letting an inner join discard a checkpoint.
CREATE TEMP TABLE IF NOT EXISTS contractor_migration_blobs (
    sha256 bytea PRIMARY KEY, payload bytea NOT NULL CHECK (sha256 = sha256(payload))
) ON COMMIT DROP;

LOCK TABLE audits, artifact_bindings, artifact_binding_revisions IN SHARE ROW EXCLUSIVE MODE;

-- Match the reserved namespace by the exact auditdomain.ArtifactNamespace
-- derivation within the same Project. Require one frozen, unheld revision.
CREATE TEMP TABLE report_page_sources ON COMMIT DROP AS
SELECT a.audit_id, r.scope_id, r.namespace, r.name, r.revision, r.version_id,
       regexp_match(r.name, '^report-a([1-9][0-9]*)-p([1-9][0-9]*)-page-([0-9]{6})[.]json$') AS parts,
       v.blob_sha256, b.retained_bytes,
       (r.hold_count = 0 AND b.frozen AND b.current_revision = r.revision
        AND b.retained_revisions = 1 AND v.media_type = 'application/json'
        AND v.git_repository_url IS NULL AND v.execution_origin IS NULL) AS eligible
FROM artifact_binding_revisions r
LEFT JOIN artifact_bindings b USING (scope_kind, scope_id, namespace, name)
JOIN artifact_versions v USING (version_id)
LEFT JOIN audits a ON a.project_id = r.scope_id AND r.namespace = 'audit-' ||
    encode(sha256(convert_to('contractor.audit.identity.v1', 'UTF8') ||
        decode('00', 'hex') || convert_to('audit', 'UTF8') || decode('00', 'hex') ||
        convert_to(a.audit_id, 'UTF8')), 'hex')
WHERE r.scope_kind = 'project' AND r.namespace ~ '^audit-[0-9a-f]{64}$'
  AND r.name LIKE 'report-a%-p%-page-%';

DO $$
BEGIN
    IF EXISTS (SELECT FROM report_page_sources s
               WHERE audit_id IS NULL OR parts IS NULL OR eligible IS NOT TRUE
                  OR retained_bytes NOT BETWEEN 1 AND 8388608)
       OR EXISTS (SELECT FROM report_page_sources s JOIN artifact_lineage l
                  ON (l.target_scope_kind, l.target_scope_id, l.target_namespace, l.target_name) =
                     ('project', s.scope_id, s.namespace, s.name)
                  OR (l.source_scope_kind, l.source_scope_id, l.source_namespace, l.source_name) =
                     ('project', s.scope_id, s.namespace, s.name))
       OR EXISTS (SELECT FROM report_page_sources s JOIN audit_artifact_links l USING (audit_id)
                  WHERE l.artifact_scope = 'project' AND l.artifact_ref->>'namespace' = s.namespace
                    AND l.artifact_ref->>'name' = s.name)
    THEN
        RAISE EXCEPTION 'Invalid, referenced or ambiguous Audit report page';
    END IF;
END $$;

INSERT INTO audit_report_pages(audit_id, audit_revision, project_revision, ordinal, payload, size_bytes, sha256)
SELECT s.audit_id, s.parts[1]::bigint, s.parts[2]::bigint, s.parts[3]::integer,
       CASE b.backend WHEN 'postgresql' THEN b.payload ELSE fs.payload END,
       b.size_bytes, b.sha256
FROM report_page_sources s
JOIN artifact_blobs b ON b.sha256 = s.blob_sha256 AND b.size_bytes = s.retained_bytes
LEFT JOIN pg_temp.contractor_migration_blobs fs ON fs.sha256 = b.sha256;

-- Inspect JSON without reserializing the stored payload. Check all generations
-- and the exact current and cumulative counts before releasing any revision.
DO $$
DECLARE
    previous text := current_setting('contractor.lifecycle_purge', true);
BEGIN
    IF (SELECT count(*) FROM report_page_sources) <> (SELECT count(*) FROM audit_report_pages)
       OR EXISTS (
           SELECT FROM audit_report_pages p
           CROSS JOIN LATERAL (SELECT convert_from(p.payload,'UTF8') AS raw) source
           CROSS JOIN LATERAL (SELECT raw::jsonb AS page) decoded
           WHERE (raw IS JSON OBJECT WITH UNIQUE KEYS AND page - 'kind' - 'entries' = '{}'::jsonb
               AND page->>'kind' IN ('tasks','executions','findings')
               AND jsonb_typeof(page->'entries') = 'array'
               AND jsonb_array_length(page->'entries') <= 200
               AND NOT EXISTS (SELECT FROM jsonb_array_elements(page->'entries') e WHERE jsonb_typeof(e) <> 'object')
           ) IS NOT TRUE
       )
       OR EXISTS (SELECT FROM audit_report_pages GROUP BY audit_id, audit_revision, project_revision
                  HAVING max(ordinal) + 1 <> count(*))
       OR EXISTS (SELECT FROM audit_report_pages GROUP BY audit_id
                  HAVING count(*) > 4096 OR sum(size_bytes) > 67108864
                      OR count(DISTINCT (audit_revision,project_revision)) > 33)
       OR EXISTS (
           SELECT FROM audits a LEFT JOIN audit_report_pages p USING (audit_id)
           WHERE a.report_progress IS NOT NULL
           GROUP BY a.audit_id, a.report_progress
           HAVING count(p.ordinal) IS DISTINCT FROM (a.report_progress->>'totalPages')::int
               OR sum(p.size_bytes) IS DISTINCT FROM (a.report_progress->>'totalBytes')::int
               OR count(DISTINCT (p.audit_revision,p.project_revision)) IS DISTINCT FROM
                   (a.report_progress->>'rebuilds')::int + 1
               OR count(p.ordinal) FILTER (WHERE p.audit_revision = (a.report_progress->>'auditRevision')::bigint
                   AND p.project_revision = (a.report_progress->>'projectRevision')::bigint)
                   IS DISTINCT FROM (a.report_progress->>'pages')::int
               OR sum(p.size_bytes) FILTER (WHERE p.audit_revision = (a.report_progress->>'auditRevision')::bigint
                   AND p.project_revision = (a.report_progress->>'projectRevision')::bigint)
                   IS DISTINCT FROM (a.report_progress->>'bytes')::int
       )
    THEN
        RAISE EXCEPTION 'Incomplete or invalid Audit report page generation';
    END IF;

    PERFORM set_config('contractor.lifecycle_purge', 'audit', true);
    DELETE FROM artifact_bindings b USING report_page_sources s
    WHERE (b.scope_kind,b.scope_id,b.namespace,b.name) = ('project',s.scope_id,s.namespace,s.name);
    DELETE FROM artifact_binding_revisions r USING report_page_sources s
    WHERE (r.scope_kind,r.scope_id,r.namespace,r.name,r.revision) =
          ('project',s.scope_id,s.namespace,s.name,s.revision);
    DELETE FROM artifact_versions v USING report_page_sources s
    WHERE v.version_id = s.version_id
      AND NOT EXISTS (SELECT FROM artifact_binding_revisions r WHERE r.version_id = v.version_id);
    DELETE FROM artifact_blobs b USING report_page_sources s
    WHERE b.sha256 = s.blob_sha256
      AND NOT EXISTS (SELECT FROM artifact_versions v WHERE v.blob_sha256 = b.sha256);
    PERFORM set_config('contractor.lifecycle_purge', coalesce(previous,''), true);
END $$;
