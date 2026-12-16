-- A repeated author pins a manifest and one or two event arrays. The one
-- consumer replaces that entire set in the same commit as the new upload.
ALTER TABLE workflow_runs ADD CONSTRAINT workflow_run_checkpoint_parts CHECK (
 worker_checkpoint IS NULL OR NOT worker_checkpoint ? 'parts' OR
 (jsonb_typeof(worker_checkpoint->'parts')='array'
 AND jsonb_array_length(worker_checkpoint->'parts') BETWEEN 1 AND 2));

CREATE OR REPLACE FUNCTION contractor_hold_worker_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE acquired jsonb:='[]'; released jsonb:='[]'; ref jsonb; k jsonb;
BEGIN
 IF OLD.worker_checkpoint IS NOT NULL THEN
  FOR ref IN SELECT value FROM jsonb_array_elements(
     jsonb_build_array(OLD.worker_checkpoint->'artifact') || coalesce(OLD.worker_checkpoint->'parts','[]')) LOOP
   released:=released || jsonb_build_array(jsonb_build_array('run',OLD.run_id,ref->>'namespace',ref->>'name',ref->>'revision'));
  END LOOP;
 END IF;
 IF TG_OP<>'DELETE' AND NEW.worker_checkpoint IS NOT NULL THEN
  IF OLD.worker_checkpoint IS NOT NULL AND
    (NEW.worker_checkpoint->'artifact', NEW.worker_checkpoint->'parts', NEW.worker_checkpoint->>'source')
      IS DISTINCT FROM
    (OLD.worker_checkpoint->'artifact', OLD.worker_checkpoint->'parts', OLD.worker_checkpoint->>'source')
    AND NOT (OLD.worker_checkpoint->>'phase'='resume' AND NEW.worker_checkpoint->>'phase'='uploaded'
      AND OLD.worker_checkpoint->>'holder'=NEW.worker_checkpoint->>'source'
      AND OLD.worker_checkpoint->>'invocation'=NEW.worker_checkpoint->>'invocation'
      AND OLD.worker_checkpoint ? 'parts' AND NEW.worker_checkpoint ? 'parts'
      AND OLD.worker_checkpoint->'artifact'<>NEW.worker_checkpoint->'artifact') THEN
   RAISE EXCEPTION 'immutable checkpoint identity' USING ERRCODE='23514';
  END IF;
  FOR ref IN SELECT value FROM jsonb_array_elements(
     jsonb_build_array(NEW.worker_checkpoint->'artifact') || coalesce(NEW.worker_checkpoint->'parts','[]')) LOOP
   k:=jsonb_build_array('run',NEW.run_id,ref->>'namespace',ref->>'name',ref->>'revision');
   IF ref->>'namespace' IS DISTINCT FROM 'checkpoints' OR EXISTS(SELECT FROM jsonb_array_elements(acquired) WHERE value=k) THEN
    RAISE EXCEPTION 'invalid checkpoint pin' USING ERRCODE='23514';
   END IF;
   IF EXISTS(SELECT FROM jsonb_array_elements(released) WHERE value=k) THEN
    PERFORM 1 FROM artifact_binding_revisions WHERE scope_kind='run' AND scope_id=NEW.run_id
     AND namespace=ref->>'namespace' AND name=ref->>'name' AND revision=ref->>'revision'
     AND hold_count>0 AND closed_at IS NULL FOR KEY SHARE;
    IF NOT FOUND THEN RAISE EXCEPTION 'missing held revision' USING ERRCODE='23503', CONSTRAINT='artifact_exact_hold'; END IF;
   END IF;
   acquired:=acquired || jsonb_build_array(k);
  END LOOP;
 END IF;
 PERFORM contractor_artifact_hold_apply(acquired,released,true);
 RETURN NULL;
END $$;
