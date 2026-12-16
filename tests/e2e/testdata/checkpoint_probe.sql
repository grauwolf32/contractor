-- Sample committed hold and ciphertext sizes in the disposable process schema.
CREATE TABLE checkpoint_samples(id text, rev text, digest bytea NOT NULL, live bigint, orphan bigint, valid boolean);
CREATE FUNCTION checkpoint_observe() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 INSERT INTO checkpoint_samples
 SELECT NEW.scope_id,NEW.revision,
  (SELECT blob_sha256 FROM artifact_versions WHERE version_id=NEW.version_id),
  coalesce(sum(x.size_bytes) FILTER (WHERE b.hold_count>0),0),
  coalesce(sum(x.size_bytes) FILTER (WHERE b.closed_at IS NOT NULL),0),
  bool_and(b.temporary AND x.backend='postgresql'
    AND position(convert_to('Rivers run downhill.', 'UTF8') IN x.payload)=0
    AND position(convert_to('How should the river report', 'UTF8') IN x.payload)=0
    AND ((b.hold_count=0)=(b.closed_at IS NOT NULL))
    AND b.hold_count = CASE
      WHEN b.revision=r.worker_checkpoint#>>'{artifact,revision}' THEN
        CASE WHEN r.worker_checkpoint ? 'fork' AND r.worker_checkpoint->>'phase'='accepted' THEN
          (r.worker_checkpoint#>>'{fork,count}')::int + (r.worker_checkpoint#>>'{fork,resume}')::boolean::int
             - greatest(0,(r.worker_checkpoint#>>'{fork,position}')::int-1)
        ELSE 1 END
      WHEN EXISTS (SELECT FROM jsonb_array_elements(r.worker_checkpoint->'parts') p WHERE p->>'revision'=b.revision) THEN 1
      ELSE 0 END)
 FROM artifact_binding_revisions b JOIN workflow_runs r ON r.run_id=b.scope_id
 JOIN artifact_versions v USING(version_id) JOIN artifact_blobs x ON x.sha256=v.blob_sha256
 WHERE b.scope_id=NEW.scope_id AND b.scope_kind='run' AND b.namespace='checkpoints';
 RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER checkpoint_observer AFTER UPDATE OF hold_count ON artifact_binding_revisions
 DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.namespace='checkpoints')
 EXECUTE FUNCTION checkpoint_observe();
