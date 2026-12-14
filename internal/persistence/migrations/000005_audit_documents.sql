-- Move only complete, unheld private document groups with unambiguous owners.
-- Preserve the exact revision and original version. Sharing a blob with an
-- independent Project binding is neither ownership nor a reason to copy it.
CREATE TEMP TABLE IF NOT EXISTS contractor_migration_blobs (
    sha256 bytea PRIMARY KEY, payload bytea NOT NULL CHECK (sha256 = sha256(payload))
) ON COMMIT DROP;

LOCK TABLE audits, audit_artifact_links, artifact_bindings, artifact_binding_revisions
    IN SHARE ROW EXCLUSIVE MODE;

CREATE TEMP TABLE private_documents ON COMMIT DROP AS
SELECT a.audit_id, r.scope_id, r.namespace, r.name, r.revision, r.version_id,
       r.created_at AS revision_at, b.created_at, b.updated_at, b.material_rank,
       v.blob_sha256, v.media_type, b.retained_bytes,
       jsonb_build_object('namespace',r.namespace,'name',r.name,'revision',r.revision) AS ref,
       'sha256:' || encode(v.blob_sha256,'hex') AS digest,
       substring(r.name FROM '^finding-export(?:-snapshot|-diagnostics|-receipt)?[.](export-[0-9a-f]{64})$') AS export_id,
       CASE
         WHEN r.name LIKE 'finding-export-receipt.%' THEN 'proof'
         WHEN r.name LIKE 'finding-export-snapshot.%' THEN 'snapshot'
         WHEN r.name LIKE 'finding-export-diagnostics.%' THEN 'diagnostics'
         WHEN r.name LIKE 'finding-export.%' THEN 'artifact'
         WHEN r.name LIKE '%-report.json' THEN 'report/machine'
         WHEN r.name LIKE '%-report.md' THEN 'report/summary'
       END AS part,
       (a.state <> 'deleting' AND r.hold_count = 0 AND b.frozen AND b.current_revision = r.revision
        AND b.retained_revisions = 1 AND v.git_repository_url IS NULL AND v.execution_origin IS NULL) AS eligible
FROM artifact_binding_revisions r
LEFT JOIN artifact_bindings b USING (scope_kind, scope_id, namespace, name)
JOIN artifact_versions v USING (version_id)
LEFT JOIN audits a ON a.project_id = r.scope_id AND r.namespace = 'audit-' ||
    encode(sha256(convert_to('contractor.audit.identity.v1', 'UTF8') ||
        decode('00', 'hex') || convert_to('audit', 'UTF8') || decode('00', 'hex') ||
        convert_to(a.audit_id, 'UTF8')), 'hex')
WHERE r.scope_kind = 'project' AND r.namespace LIKE 'audit-%';

CREATE UNIQUE INDEX private_document_part ON private_documents(audit_id, export_id, part) NULLS NOT DISTINCT;
ANALYZE private_documents;

DO $$
BEGIN
    IF EXISTS (
        SELECT FROM private_documents d
        WHERE (eligible AND part IS NOT NULL AND audit_id IS NOT NULL
            AND (export_id IS NOT NULL OR part IN ('report/machine','report/summary'))
            AND media_type = CASE part WHEN 'report/summary' THEN 'text/markdown' ELSE 'application/json' END
            AND retained_bytes BETWEEN 1 AND CASE part
                WHEN 'report/machine' THEN 67108864 WHEN 'report/summary' THEN 65536
                WHEN 'proof' THEN 8192 WHEN 'diagnostics' THEN 4194304 ELSE 16777216 END) IS NOT TRUE
    ) OR EXISTS (
        SELECT FROM private_documents d JOIN eval_evidence_refs e
          ON (e.scope_kind,e.scope_id,e.namespace,e.name,e.revision) = ('project',d.scope_id,d.namespace,d.name,d.revision)
    ) OR EXISTS (
        SELECT FROM private_documents d JOIN artifact_lineage l
          ON (l.target_scope_kind,l.target_scope_id,l.target_namespace,l.target_name) = ('project',d.scope_id,d.namespace,d.name)
          OR (l.source_scope_kind,l.source_scope_id,l.source_namespace,l.source_name) = ('project',d.scope_id,d.namespace,d.name)
    ) OR EXISTS (
        SELECT FROM private_documents GROUP BY audit_id, export_id
        HAVING count(*) <> CASE WHEN export_id IS NULL THEN 2 ELSE 4 END
    ) THEN
        RAISE EXCEPTION 'Invalid, incomplete, referenced or ambiguous private Audit document group';
    END IF;

    -- Both directions matter: a stale link or a document without its exact
    -- reciprocal link must abort the complete migration.
    IF EXISTS (
        SELECT FROM (SELECT * FROM private_documents WHERE export_id IS NULL) d
        FULL JOIN (SELECT * FROM audit_artifact_links
                   WHERE logical_key IN ('report/machine','report/summary')
                      OR logical_key LIKE 'finding-export/%'
                      OR (artifact_scope='project' AND artifact_ref->>'namespace' LIKE 'audit-%')) l
          ON d.audit_id=l.audit_id AND d.part=l.logical_key
        WHERE (l.artifact_scope='project' AND l.artifact_ref=d.ref AND l.artifact_digest=d.digest
            AND l.media_type=d.media_type AND l.size_bytes=d.retained_bytes
            AND d.name='report-a'||(l.source_provenance->>'auditRevision')||'-p'||
                (l.source_provenance->>'projectFindingRevision')||'-report.'||
                CASE d.part WHEN 'report/machine' THEN 'json' ELSE 'md' END
            AND d.name ~ '^report-a[1-9][0-9]*-p[1-9][0-9]*-report[.](json|md)$') IS NOT TRUE
    ) OR EXISTS (
        SELECT FROM private_documents WHERE export_id IS NULL GROUP BY audit_id
        HAVING count(DISTINCT split_part(name,'-report.',1)) <> 1
    ) THEN
        RAISE EXCEPTION 'Private Audit report pair does not match exact links';
    END IF;
END $$;

-- Digest checks stream one original document at a time. Decode only one
-- bounded four-part export group before discarding its redundant fourth file.
CREATE TEMP VIEW private_document_bytes AS
SELECT d.*, CASE b.backend WHEN 'postgresql' THEN b.payload ELSE fs.payload END AS payload
FROM private_documents d
LEFT JOIN artifact_blobs b ON b.sha256 = d.blob_sha256 AND b.size_bytes = d.retained_bytes
LEFT JOIN pg_temp.contractor_migration_blobs fs ON fs.sha256=b.sha256;

DO $$
DECLARE
    group_key record;
    doc record;
    raw text;
    proof jsonb;
    snapshot jsonb;
    sarif jsonb;
    diagnostics jsonb;
    result jsonb;
    properties jsonb;
BEGIN
    IF EXISTS (SELECT FROM private_document_bytes
               WHERE sha256(payload) IS DISTINCT FROM blob_sha256 OR octet_length(payload) <> retained_bytes)
    THEN
        RAISE EXCEPTION 'Missing or corrupt private Audit document';
    END IF;
    FOR group_key IN SELECT DISTINCT audit_id, export_id FROM private_documents WHERE export_id IS NOT NULL LOOP
        FOR doc IN SELECT * FROM private_document_bytes
                   WHERE audit_id=group_key.audit_id AND export_id=group_key.export_id
        LOOP
            raw := convert_from(doc.payload,'UTF8');
            IF NOT (raw IS JSON OBJECT WITH UNIQUE KEYS) THEN
                RAISE EXCEPTION 'Malformed Audit export document';
            END IF;
            CASE doc.part
              WHEN 'proof' THEN proof := raw::jsonb;
              WHEN 'snapshot' THEN snapshot := raw::jsonb;
              WHEN 'artifact' THEN sarif := raw::jsonb;
              WHEN 'diagnostics' THEN diagnostics := raw::jsonb;
            END CASE;
        END LOOP;
        result := proof->'published';
        properties := sarif #> '{runs,0,properties,contractor}';
        IF (proof->>'schema'='contractor.findings.export-publication.v1'
            AND snapshot->>'schema'='contractor.findings.export-snapshot.v2'
            AND diagnostics->>'schema'='contractor.findings.export-diagnostics.v1'
            AND snapshot->>'audit_id'=group_key.audit_id AND diagnostics->>'audit_id'=group_key.audit_id
            AND properties->>'audit_id'=group_key.audit_id
            AND snapshot->>'request_digest' = proof->>'request_digest'
            AND properties->>'request_digest'=proof->>'request_digest'
            AND proof->>'request_digest' ~ '^sha256:[0-9a-f]{64}$'
            AND properties->>'snapshot_digest'=result #>> '{snapshot,digest}'
            AND properties->>'snapshot_at'=snapshot->>'snapshot_at'
            AND result->>'snapshotAt'=snapshot->>'snapshot_at'
            AND result->>'exportId'=group_key.export_id
            AND result->'replayed'='false'::jsonb
            AND group_key.export_id='export-'||encode(sha256(convert_to(
                '['||to_json(group_key.audit_id)::text||','||to_json(snapshot #>> '{request,clientKey}')::text||']','UTF8')),'hex')
            AND jsonb_array_length(snapshot->'results') BETWEEN 0 AND 256
            AND result->'selectedCount'=to_jsonb(jsonb_array_length(snapshot->'results'))
            AND result->'selectedCount'=properties->'selected_count'
            AND jsonb_array_length(sarif->'runs')=1
            AND result->'resultCount'=to_jsonb(jsonb_array_length(sarif #> '{runs,0,results}'))
            AND result->'resultCount'=properties->'result_count'
            AND result->'warningCount'=to_jsonb(jsonb_array_length(diagnostics->'items'))
        ) IS NOT TRUE OR EXISTS (
            SELECT FROM private_documents d
            WHERE d.audit_id=group_key.audit_id AND d.export_id=group_key.export_id AND d.part<>'proof'
              AND result->d.part IS DISTINCT FROM jsonb_build_object('ref',d.ref,'digest',d.digest,
                  'mediaType',d.media_type,'sizeBytes',d.retained_bytes)
        ) THEN
            RAISE EXCEPTION 'Private Audit export does not match its original exact group';
        END IF;
    END LOOP;
END $$;

INSERT INTO artifact_scopes(scope_kind,scope_id)
SELECT DISTINCT 'audit',audit_id FROM private_documents ON CONFLICT DO NOTHING;
INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id,created_at)
SELECT 'audit',audit_id,namespace,name,revision,version_id,revision_at
FROM private_documents WHERE part<>'proof';
INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,frozen,created_at,updated_at,
                              retained_revisions,retained_bytes,material_rank)
SELECT 'audit',audit_id,namespace,name,revision,true,created_at,updated_at,1,retained_bytes,material_rank
FROM private_documents WHERE part<>'proof';

-- Activation previously stored a correct frozen Audit input and baseline
-- but omitted the link scope column. Repair only a proven exact match. The
-- owner constraint below rejects any unproven Project assertion link.
UPDATE audit_artifact_links l SET artifact_scope='audit'
FROM audits a
JOIN artifact_bindings b ON b.scope_kind='audit' AND b.scope_id=a.audit_id
    AND b.namespace='inputs' AND b.name='assertion-source' AND b.frozen
JOIN artifact_binding_revisions r ON (r.scope_kind,r.scope_id,r.namespace,r.name,r.revision)=
    (b.scope_kind,b.scope_id,b.namespace,b.name,b.current_revision)
JOIN artifact_versions v USING(version_id)
JOIN artifact_blobs bytes ON bytes.sha256=v.blob_sha256
WHERE l.audit_id=a.audit_id AND l.logical_key='assertion-source' AND l.artifact_scope='project'
  AND l.artifact_ref=jsonb_build_object('namespace',r.namespace,'name',r.name,'revision',r.revision)
  AND l.artifact_digest='sha256:'||encode(v.blob_sha256,'hex') AND l.media_type=v.media_type
  AND l.size_bytes=bytes.size_bytes
  AND l.source_provenance->'source'=a.baseline_snapshot #> '{initial_assertions,source}'
  AND l.source_provenance->'source'=jsonb_build_object('scope_kind','audit','scope_id',a.audit_id,
      'ref',l.artifact_ref,'digest',l.artifact_digest,'media_type',l.media_type,'size_bytes',l.size_bytes);

UPDATE audit_artifact_links SET artifact_scope='audit' WHERE logical_key IN ('report/machine','report/summary');
INSERT INTO audit_artifact_links(audit_id,artifact_scope,logical_key,artifact_ref,artifact_digest,media_type,
                                 size_bytes,source_provenance,created_at)
SELECT audit_id,'audit','finding-export/'||name,ref,digest,media_type,retained_bytes,'{}'::jsonb,created_at
FROM private_documents WHERE export_id IS NOT NULL AND part<>'proof';

DROP VIEW private_document_bytes;
DO $$
DECLARE previous text := current_setting('contractor.lifecycle_purge',true);
BEGIN
    PERFORM set_config('contractor.lifecycle_purge','audit',true);
    DELETE FROM artifact_bindings b USING private_documents d
    WHERE (b.scope_kind,b.scope_id,b.namespace,b.name)=('project',d.scope_id,d.namespace,d.name);
    DELETE FROM artifact_binding_revisions r USING private_documents d
    WHERE (r.scope_kind,r.scope_id,r.namespace,r.name,r.revision)=('project',d.scope_id,d.namespace,d.name,d.revision);
    DELETE FROM artifact_versions v USING private_documents d
    WHERE d.part='proof' AND v.version_id=d.version_id
      AND NOT EXISTS (SELECT FROM artifact_binding_revisions r WHERE r.version_id=v.version_id);
    DELETE FROM artifact_blobs b USING private_documents d
    WHERE d.part='proof' AND b.sha256=d.blob_sha256
      AND NOT EXISTS (SELECT FROM artifact_versions v WHERE v.blob_sha256=b.sha256);
    PERFORM set_config('contractor.lifecycle_purge',coalesce(previous,''),true);
END $$;

-- Reserved Project writes and the old exception during Project drain are gone.
SET CONSTRAINTS ALL IMMEDIATE;
ALTER TABLE artifact_bindings ADD CONSTRAINT project_no_private_audit_documents
    CHECK (scope_kind<>'project' OR namespace NOT LIKE 'audit-%');
DROP TRIGGER artifact_bindings_project_admission ON artifact_bindings;
DROP TRIGGER artifact_scopes_project_admission ON artifact_scopes;
DROP FUNCTION contractor_guard_project_artifact_binding_admission();
DROP FUNCTION contractor_guard_project_artifact_scope_admission();
CREATE TRIGGER artifact_bindings_project_admission BEFORE INSERT OR UPDATE ON artifact_bindings
    FOR EACH ROW WHEN (NEW.scope_kind='project') EXECUTE FUNCTION contractor_guard_project_artifact_admission();
CREATE TRIGGER artifact_scopes_project_admission BEFORE INSERT ON artifact_scopes
    FOR EACH ROW EXECUTE FUNCTION contractor_guard_project_artifact_admission();

ALTER TABLE audit_artifact_links ADD CONSTRAINT audit_private_document_owner
    CHECK (artifact_scope='audit' OR (logical_key NOT IN ('report/machine','report/summary','assertion-source')
        AND logical_key NOT LIKE 'finding-export/%'));
CREATE TRIGGER audit_document_identity BEFORE UPDATE OF audit_id,logical_key,artifact_scope,artifact_ref,
    artifact_digest,media_type,size_bytes ON audit_artifact_links
    FOR EACH ROW WHEN (OLD.logical_key IN ('report/machine','report/summary','assertion-source') OR OLD.logical_key LIKE 'finding-export/%')
    EXECUTE FUNCTION contractor_protect_immutable_history();
CREATE INDEX audit_artifact_links_public_ordinal_idx ON audit_artifact_links(audit_id,material_ordinal)
    WHERE logical_key NOT LIKE 'finding-export/%';
