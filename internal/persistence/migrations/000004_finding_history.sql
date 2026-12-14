-- Immutable facts belong to the selected source. A Run and an Audit can
-- disappear independently. The receipt is deleted last by bounded Project
-- cleanup, never through an unbounded cascade.
-- Keep the existing purge index as the composite FK target so a record
-- cannot name another Project's source, even on an accidental direct write.
DROP INDEX finding_proposal_receipts_project_idx;
CREATE UNIQUE INDEX finding_proposal_receipts_project_idx ON finding_proposal_receipts(project_id,receipt_id);
CREATE TABLE finding_source_history (
    project_id text NOT NULL REFERENCES projects(project_id) ON DELETE RESTRICT,
    receipt_id text NOT NULL,
    FOREIGN KEY(project_id,receipt_id) REFERENCES finding_proposal_receipts(project_id,receipt_id) ON DELETE RESTRICT,
    history_id text COLLATE "C" NOT NULL CHECK (octet_length(history_id) BETWEEN 1 AND 128),
    kind text NOT NULL CHECK (kind IN ('validation','retest','source-discovery','execution',
       'operations','audit-import','direct-verification','analyst-edit','evidence','judgment')),
    run_id text,
    audit_id text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    launch jsonb,
    workflow bytea CHECK (octet_length(workflow) BETWEEN 1 AND 1048576),
    execution jsonb,
    operations jsonb,
    imported jsonb,
    direct jsonb,
    edit jsonb,
    artifact jsonb,
    logical_key text CHECK (octet_length(logical_key) BETWEEN 1 AND 512),
    provenance bytea CHECK (octet_length(provenance) BETWEEN 1 AND 1048576),
    source_count integer NOT NULL DEFAULT 0 CHECK (source_count BETWEEN 0 AND 256),
    source_bytes bigint NOT NULL DEFAULT 0 CHECK (source_bytes BETWEEN 0 AND 8388608),
    detail_bytes integer GENERATED ALWAYS AS
        (octet_length(coalesce(launch,execution,operations,imported,direct,edit,artifact)::text)) STORED
        CHECK (detail_bytes BETWEEN 1 AND 1043456),
    PRIMARY KEY (project_id,receipt_id,history_id),
    CHECK ((run_id IS NOT NULL) = (kind NOT IN ('direct-verification','analyst-edit'))),
    CHECK ((audit_id IS NOT NULL) = (kind IN ('direct-verification','audit-import'))),
    CHECK ((launch IS NOT NULL) = (kind IN ('source-discovery','validation','retest'))),
    CHECK ((workflow IS NOT NULL) = (launch IS NOT NULL)),
    CHECK ((execution IS NOT NULL) = (kind='execution')),
    CHECK ((operations IS NOT NULL) = (kind='operations')),
    CHECK ((imported IS NOT NULL) = (kind='audit-import')),
    CHECK ((direct IS NOT NULL) = (kind='direct-verification')),
    CHECK ((edit IS NOT NULL) = (kind='analyst-edit')),
    CHECK ((artifact IS NOT NULL) = (kind IN ('evidence','judgment'))),
    CHECK ((logical_key IS NOT NULL) = (artifact IS NOT NULL)),
    CHECK ((provenance IS NOT NULL) = (artifact IS NOT NULL)),
    CHECK (kind='evidence' OR (source_count=0 AND source_bytes=0)),
    CHECK (artifact IS NULL OR (artifact->'ref'->>'namespace'='finding-materials' AND
       artifact->>'mediaType'='application/json' AND artifact->'ref'->>'revision' IS NOT NULL) IS TRUE)
);
CREATE INDEX finding_history_run ON finding_source_history(project_id,receipt_id,run_id,history_id)
 WHERE logical_key IS NOT NULL;
CREATE UNIQUE INDEX finding_history_submission ON finding_source_history(project_id,receipt_id,run_id,logical_key)
 WHERE logical_key IS NOT NULL;
CREATE UNIQUE INDEX finding_history_result ON finding_source_history(project_id,receipt_id,(artifact->'ref'))
 WHERE kind='judgment';
CREATE TRIGGER finding_history_immutable BEFORE UPDATE ON finding_source_history
 FOR EACH ROW EXECUTE FUNCTION contractor_protect_immutable_history();
CREATE TRIGGER finding_history_project_purge BEFORE DELETE ON finding_source_history
 FOR EACH ROW EXECUTE FUNCTION contractor_protect_finding_proposal_receipt_retention();

-- Verified external objects are provided by the offline migrator. On a
-- database without filesystem dependencies this table can stay empty.
CREATE TEMP TABLE IF NOT EXISTS contractor_migration_blobs (
 sha256 bytea PRIMARY KEY, payload bytea NOT NULL CHECK(sha256=sha256(payload))
) ON COMMIT DROP;
CREATE TEMP TABLE converted_finding_history ON COMMIT DROP AS
SELECT r.scope_id AS project_id,r.name,r.revision,r.version_id,v.blob_sha256,
 r.hold_count,b.created_at,b.frozen,b.current_revision,b.retained_revisions,
 v.media_type,z.size_bytes,coalesce(z.payload,m.payload) AS payload
 FROM artifact_binding_revisions r
 LEFT JOIN artifact_bindings b USING(scope_kind,scope_id,namespace,name)
 JOIN artifact_versions v USING(version_id)
 JOIN artifact_blobs z ON z.sha256=v.blob_sha256
 LEFT JOIN pg_temp.contractor_migration_blobs m ON m.sha256=v.blob_sha256
 WHERE r.scope_kind='project' AND r.namespace='finding-history';

-- Never rewrite a pin inside a frozen document or remove a held input.
-- A reader must resolve such dependencies before this installation can switch.
DO $$
DECLARE
 v record;
 j jsonb;
 k text;
 rid text;
 run text;
 key text;
 input jsonb;
 identity text;
 subject text;
 role text;
BEGIN
 FOR v IN SELECT * FROM converted_finding_history LOOP
  IF v.hold_count<>0 OR EXISTS (
    SELECT 1 FROM artifact_lineage WHERE source_scope_kind='project' AND source_scope_id=v.project_id
    AND source_namespace='finding-history' AND source_name=v.name
  ) THEN
    RAISE EXCEPTION 'held Finding history Project % record % revision %', v.project_id,v.name,v.revision;
  END IF;
  IF v.frozen IS NOT TRUE OR v.retained_revisions<>1 OR v.current_revision<>v.revision
    OR v.media_type<>'application/json' OR v.size_bytes>1048576
    OR v.payload IS NULL OR octet_length(v.payload)<>v.size_bytes OR sha256(v.payload)<>v.blob_sha256
    OR NOT (convert_from(v.payload,'UTF8') IS JSON OBJECT WITH UNIQUE KEYS) THEN
    RAISE EXCEPTION 'invalid or unavailable Finding history Project % record % revision %', v.project_id,v.name,v.revision;
  END IF;
  j:=convert_from(v.payload,'UTF8')::jsonb;
  k:=j->>'kind';
  rid:=j->>'receiptId';
  run:=coalesce(j->>'runId',j#>>'{origin,runId}',j#>>'{original,runId}');
  key:=j#>>'{link,logicalKey}';
  IF j->>'schema' IS DISTINCT FROM 'contractor.finding.source-history.v1' OR NOT EXISTS(
    SELECT 1 FROM finding_proposal_receipts WHERE receipt_id=rid AND project_id=v.project_id
  ) THEN
    RAISE EXCEPTION 'unresolved Finding source Project % record % revision %', v.project_id,v.name,v.revision;
  END IF;
  IF j#>>'{finding,baseline,namespace}'='finding-history'
     OR j#>>'{link,sourceProvenance,finding,baseline,namespace}'='finding-history' THEN
    RAISE EXCEPTION 'immutable Finding baseline Project % record % embeds retired reference %', v.project_id,v.name,
      coalesce(j#>'{finding,baseline}',j#>'{link,sourceProvenance,finding,baseline}');
  END IF;
  -- A syntactically valid document at a different key would become
  -- undiscoverable by the owner after cutover. Reject it before removal.
  identity:='s.'||translate(rtrim(encode(sha256(convert_to(rid,'UTF8')),'base64'),'='),'+/','-_')||'.';
  IF k IN ('judgment','evidence') THEN
   identity:=identity||'check-'||left(encode(sha256(convert_to(run,'UTF8')),'hex'),33)||'.'||
     left(encode(sha256(convert_to(key,'UTF8')),'hex'),40);
  ELSE
   role:=CASE WHEN k IN ('validation','retest') THEN 'check-launch' WHEN k='execution' THEN 'check-execution' ELSE k END;
   subject:=CASE k
    WHEN 'audit-import' THEN j#>>'{original,auditId}'
    WHEN 'direct-verification' THEN j#>>'{original,recordId}'
    WHEN 'analyst-edit' THEN (j#>>'{original,findingId}')||':'||(j#>>'{original,revision}')
    ELSE run END;
   identity:=identity||role||'.'||translate(rtrim(encode(sha256(convert_to(subject,'UTF8')),'base64'),'='),'+/','-_');
  END IF;
  IF identity IS DISTINCT FROM v.name THEN
   RAISE EXCEPTION 'invalid Finding identity Project % record % revision %', v.project_id,v.name,v.revision;
  END IF;
  IF k IN ('judgment','evidence') AND (j#>>'{link,scope}' IS DISTINCT FROM 'project' OR NOT EXISTS (
   SELECT 1 FROM artifact_binding_revisions r
    JOIN artifact_bindings b USING(scope_kind,scope_id,namespace,name)
    JOIN artifact_versions av USING(version_id)
    JOIN artifact_blobs z ON z.sha256=av.blob_sha256
   WHERE r.scope_kind='project' AND r.scope_id=v.project_id AND b.frozen AND b.current_revision=r.revision
    AND r.namespace=j#>>'{link,artifact,ref,namespace}' AND r.name=j#>>'{link,artifact,ref,name}'
    AND r.revision=j#>>'{link,artifact,ref,revision}' AND av.media_type=j#>>'{link,artifact,mediaType}'
    AND 'sha256:'||encode(z.sha256,'hex')=j#>>'{link,artifact,digest}'
    AND z.size_bytes=(j#>>'{link,artifact,sizeBytes}')::bigint
  )) THEN
   RAISE EXCEPTION 'unresolved Finding result Project % record % revision %',v.project_id,v.name,v.revision;
  END IF;
  input:=jsonb_build_object('proposal',j->'proposal','evidence',j->'evidence');
  INSERT INTO finding_source_history(project_id,receipt_id,history_id,kind,run_id,audit_id,created_at,
    launch,workflow,execution,operations,imported,direct,edit,artifact,logical_key,provenance,source_count,source_bytes)
  VALUES (v.project_id,rid,v.name,k,run,j#>>'{original,auditId}',v.created_at,
   CASE WHEN k IN ('validation','retest','source-discovery') THEN
    jsonb_strip_nulls(jsonb_build_object('finding',j->'finding','target',j->'target','source',j->'source',
       'baseline',j->'baseline','workflow',(j#>>'{workflow,ref,name}')||'@'||(j#>>'{workflow,ref,version}')))||
    jsonb_build_object('inputs',input) END,
   convert_to((j->'workflow')::text,'UTF8'),
   CASE WHEN k='execution' THEN j-ARRAY['schema','kind','receiptId','runId'] END,
   j->'operations',
   CASE WHEN k='audit-import' THEN j->'materials' END,
   CASE WHEN k='direct-verification' THEN ((j->'original')-'auditId')||(j->'materials') END,
   CASE WHEN k='analyst-edit' THEN j->'original' END,
   j#>'{link,artifact}',key,convert_to((j#>'{link,sourceProvenance}')::text,'UTF8'),
   coalesce((j->>'sourceCount')::integer,0),coalesce((j->>'sourceBytes')::bigint,0));
 END LOOP;
END $$;

-- Existing retention guards require the ordinary eviction order. Keep
-- versions and blobs that still back another binding or a user upload.
SELECT set_config('contractor.artifact_retention','evict',true);
DELETE FROM artifact_bindings WHERE scope_kind='project' AND namespace='finding-history';
DELETE FROM artifact_binding_revisions WHERE scope_kind='project' AND namespace='finding-history';
DELETE FROM artifact_versions v USING converted_finding_history h
 WHERE v.version_id=h.version_id AND NOT EXISTS (
  SELECT 1 FROM artifact_binding_revisions r WHERE r.version_id=v.version_id);
DELETE FROM artifact_blobs b USING converted_finding_history h
 WHERE b.sha256=h.blob_sha256 AND NOT EXISTS (
  SELECT 1 FROM artifact_versions v WHERE v.blob_sha256=b.sha256);
SELECT set_config('contractor.artifact_retention','',true);
