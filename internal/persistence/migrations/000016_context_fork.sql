-- An uploaded generation starts with its existing single hold. At acceptance
-- assign one additional strict hold per planned reader, excluding the reader
-- represented by that original hold. Each committed branch drops one. The
-- ordinary checkpoint trigger still owns replacement and final release.
ALTER TABLE workflow_runs ADD CONSTRAINT workflow_run_fork_shape CHECK (
 worker_checkpoint IS NULL OR NOT worker_checkpoint ? 'fork' OR
 (jsonb_typeof(worker_checkpoint->'fork')='object' AND
  (worker_checkpoint->'fork') ?& ARRAY['position','count','resume'] AND
  jsonb_typeof(worker_checkpoint#>'{fork,resume}')='boolean' AND
  (worker_checkpoint#>>'{fork,count}')::int BETWEEN 1 AND 8 AND
  (worker_checkpoint#>>'{fork,position}')::int BETWEEN 0 AND
    (worker_checkpoint#>>'{fork,count}')::int + (worker_checkpoint#>>'{fork,resume}')::boolean::int AND
  worker_checkpoint->>'phase' IN ('uploaded','accepted') AND NOT worker_checkpoint ? 'parts'));

CREATE FUNCTION contractor_fork_extra_holds(h jsonb) RETURNS integer LANGUAGE sql IMMUTABLE AS $$
 SELECT CASE WHEN h ? 'fork' AND h->>'phase'='accepted' THEN
  (h#>>'{fork,count}')::int + (h#>>'{fork,resume}')::boolean::int -
   greatest(1,(h#>>'{fork,position}')::int)
 ELSE 0 END
$$;

CREATE FUNCTION contractor_hold_fork_readers() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE delta int; ref jsonb; change_keys jsonb;
BEGIN
 delta:=contractor_fork_extra_holds(OLD.worker_checkpoint);
 IF TG_OP<>'DELETE' THEN
  delta:=delta-contractor_fork_extra_holds(NEW.worker_checkpoint);
 END IF;
 IF delta=0 THEN RETURN NULL; END IF;
 ref:=OLD.worker_checkpoint->'artifact';
 SELECT jsonb_agg(jsonb_build_array('run',OLD.run_id,ref->>'namespace',ref->>'name',ref->>'revision'))
 INTO change_keys FROM generate_series(1,abs(delta));
 IF delta>0 THEN
  PERFORM contractor_artifact_hold_apply('[]',change_keys,true);
 ELSE
  PERFORM contractor_artifact_hold_apply(change_keys,'[]',true);
 END IF;
 RETURN NULL;
END $$;
CREATE TRIGGER workflow_runs_fork_hold AFTER UPDATE ON workflow_runs
 FOR EACH ROW WHEN (OLD.worker_checkpoint IS DISTINCT FROM NEW.worker_checkpoint AND OLD.worker_checkpoint ? 'fork')
 EXECUTE FUNCTION contractor_hold_fork_readers();
CREATE TRIGGER workflow_runs_fork_release AFTER DELETE ON workflow_runs
 FOR EACH ROW WHEN (OLD.worker_checkpoint ? 'fork')
 EXECUTE FUNCTION contractor_hold_fork_readers();
