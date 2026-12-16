-- One indexed deadline for the optional local continuation. The decision
-- and active-work clocks remain independent of this allocation deadline.
ALTER TABLE workflow_runs DROP CONSTRAINT workflow_run_checkpoint_shape,
 ADD CONSTRAINT workflow_run_checkpoint_shape CHECK(worker_checkpoint IS NULL OR
   (jsonb_typeof(worker_checkpoint)='object' AND octet_length(worker_checkpoint::text)<=8192
    AND worker_checkpoint ?& ARRAY['source','holder','phase','artifact','keyId']
    AND worker_checkpoint->>'phase' IN ('uploaded','holding','accepted','waiting','resume')
    AND (worker_checkpoint->>'phase'<>'holding' OR
        (jsonb_typeof(worker_checkpoint->'holdUntilUs') IS NOT DISTINCT FROM 'number'
         AND (worker_checkpoint->>'holdUntilUs')::bigint>0 AND input_stage_id IS NOT NULL))
    AND worker_checkpoint#>>'{artifact,namespace}'='checkpoints'
    AND coalesce(length(worker_checkpoint#>>'{artifact,name}'),0) BETWEEN 1 AND 128
    AND coalesce(length(worker_checkpoint#>>'{artifact,revision}'),0)>0));
CREATE INDEX workflow_runs_author_hold_due_idx ON workflow_runs
 (((worker_checkpoint->>'holdUntilUs')::bigint),run_id) WHERE worker_checkpoint ? 'holdUntilUs' AND worker_checkpoint->>'phase' IN ('holding','accepted');
