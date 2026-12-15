-- One private generation per Run. Only the exact pin, its identity and
-- authenticated control data are held here. ArtifactStore owns all events.
ALTER TABLE workflow_runs ADD COLUMN worker_checkpoint jsonb,
 ADD CONSTRAINT workflow_run_checkpoint_shape CHECK(worker_checkpoint IS NULL OR
   (jsonb_typeof(worker_checkpoint)='object' AND octet_length(worker_checkpoint::text)<=8192
    AND worker_checkpoint ?& ARRAY['source','holder','phase','artifact','keyId']
    AND worker_checkpoint->>'phase' IN ('uploaded','accepted','waiting','resume')
    AND worker_checkpoint#>>'{artifact,namespace}'='checkpoints'
    AND coalesce(length(worker_checkpoint#>>'{artifact,name}'),0) BETWEEN 1 AND 128
    AND coalesce(length(worker_checkpoint#>>'{artifact,revision}'),0)>0));
CREATE INDEX workflow_runs_checkpoint_key ON workflow_runs ((worker_checkpoint->>'keyId'))
 WHERE worker_checkpoint IS NOT NULL;

CREATE FUNCTION contractor_close_worker_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 NEW.worker_checkpoint := NULL;
 RETURN NEW;
END $$;
CREATE TRIGGER workflow_runs_close_checkpoint BEFORE UPDATE OF state ON workflow_runs
 FOR EACH ROW WHEN (OLD.worker_checkpoint IS NOT NULL AND NEW.state IN ('succeeded','failed','cancelled','cancelling'))
 EXECUTE FUNCTION contractor_close_worker_checkpoint();

-- Changing holder in place keeps a single hold across every transfer.
-- A surviving binding is locked and checked even for a net-zero transfer.
CREATE FUNCTION contractor_hold_worker_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE acquired jsonb:='[]'; released jsonb:='[]'; ref jsonb;
BEGIN
 IF TG_OP<>'DELETE' AND NEW.worker_checkpoint IS NOT NULL THEN
  ref:=NEW.worker_checkpoint->'artifact';
  IF OLD.worker_checkpoint IS NOT NULL THEN
   IF ref IS DISTINCT FROM OLD.worker_checkpoint->'artifact' OR
      NEW.worker_checkpoint->>'source' IS DISTINCT FROM OLD.worker_checkpoint->>'source' THEN
     RAISE EXCEPTION 'immutable checkpoint identity' USING ERRCODE='23514';
   END IF;
   PERFORM 1 FROM artifact_binding_revisions WHERE scope_kind='run' AND scope_id=NEW.run_id
    AND namespace=ref->>'namespace' AND name=ref->>'name' AND revision=ref->>'revision'
    AND hold_count>0 FOR KEY SHARE;
   IF NOT FOUND THEN RAISE EXCEPTION 'missing held revision' USING ERRCODE='23503', CONSTRAINT='artifact_exact_hold'; END IF;
  END IF;
  acquired:=jsonb_build_array(jsonb_build_array('run',NEW.run_id,ref->>'namespace',ref->>'name',ref->>'revision'));
 END IF;
 IF OLD.worker_checkpoint IS NOT NULL THEN
  ref:=OLD.worker_checkpoint->'artifact';
  released:=jsonb_build_array(jsonb_build_array('run',OLD.run_id,ref->>'namespace',ref->>'name',ref->>'revision'));
 END IF;
 PERFORM contractor_artifact_hold_apply(acquired,released,true);
 RETURN NULL;
END $$;
CREATE TRIGGER workflow_runs_checkpoint_hold AFTER UPDATE ON workflow_runs
 FOR EACH ROW WHEN (OLD.worker_checkpoint IS DISTINCT FROM NEW.worker_checkpoint)
 EXECUTE FUNCTION contractor_hold_worker_checkpoint();
CREATE TRIGGER workflow_runs_checkpoint_release AFTER DELETE ON workflow_runs
 FOR EACH ROW WHEN (OLD.worker_checkpoint IS NOT NULL)
 EXECUTE FUNCTION contractor_hold_worker_checkpoint();
