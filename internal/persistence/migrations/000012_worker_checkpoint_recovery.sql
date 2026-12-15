-- The admission deadline is persisted with the upload, before any acknowledgement.
ALTER TABLE workflow_runs ADD CONSTRAINT workflow_run_checkpoint_deadline CHECK (
 worker_checkpoint IS NULL OR (jsonb_typeof(worker_checkpoint->'deadlineUs') IS NOT DISTINCT FROM 'number'
 AND (worker_checkpoint->>'deadlineUs')::bigint > 0));
CREATE INDEX workflow_runs_checkpoint_due_idx ON workflow_runs
 (((worker_checkpoint->>'deadlineUs')::bigint),run_id) WHERE worker_checkpoint->>'phase'='uploaded';
CREATE INDEX workflow_runs_checkpoint_owner_idx ON workflow_runs(owner_id)
 WHERE worker_checkpoint IS NOT NULL;

-- Only the request identity and receipt time survive a terminal Worker decision.
ALTER TABLE workflow_runs DROP CONSTRAINT workflow_run_input_shape,
 ADD CONSTRAINT workflow_run_input_shape CHECK (
   (input_stage_id IS NOT NULL AND octet_length(input_stage_id) BETWEEN 1 AND 256
    AND input_answered_at IS NOT NULL AND isfinite(input_answered_at)
    AND input_body IS NULL AND input_key_id IS NULL AND input_expires_at IS NULL
    AND input_active_until IS NULL AND input_remaining_us IS NULL
    AND worker_checkpoint IS NULL AND (state='cancelling' OR state IN ('succeeded','failed','cancelled')))
   OR (input_stage_id IS NULL AND input_expires_at IS NULL AND input_key_id IS NULL
    AND input_remaining_us IS NULL AND input_body IS NULL AND input_answered_at IS NULL AND input_active_until IS NULL)
   OR (input_stage_id IS NOT NULL AND octet_length(input_stage_id) BETWEEN 1 AND 256
    AND input_expires_at IS NOT NULL AND isfinite(input_expires_at)
    AND input_remaining_us IS NOT NULL AND input_remaining_us > 0
    AND input_key_id IS NOT NULL AND input_key_id ~ '^sha256:[0-9a-f]{64}$'
    AND input_body IS NOT NULL AND octet_length(input_body) BETWEEN 29 AND 4380
    AND ((input_answered_at IS NULL AND input_active_until IS NULL AND state='running')
     OR (input_answered_at IS NOT NULL AND input_answered_at < input_expires_at
      AND (input_active_until IS NULL OR input_active_until > input_answered_at)))));

CREATE OR REPLACE FUNCTION contractor_close_worker_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 NEW.worker_checkpoint := NULL;
 IF NEW.input_answered_at IS NOT NULL THEN
  NEW.input_body := NULL;
  NEW.input_key_id := NULL;
  NEW.input_expires_at := NULL;
  NEW.input_active_until := NULL;
  NEW.input_remaining_us := NULL;
 END IF;
 RETURN NEW;
END $$;
