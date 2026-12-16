-- One current decision per Run. Neither claim probes nor list projections read
-- the protected body. A user reply never extends the active execution budget.
ALTER TABLE workflow_runs
 ADD COLUMN input_stage_id text,
 ADD COLUMN input_expires_at timestamptz,
 ADD COLUMN input_remaining_us bigint,
 ADD COLUMN input_key_id text,
 ADD COLUMN input_body bytea,
 ADD COLUMN input_answered_at timestamptz,
 ADD COLUMN input_active_until timestamptz,
 ADD COLUMN awaiting_input boolean GENERATED ALWAYS AS
   (input_stage_id IS NOT NULL AND input_answered_at IS NULL) STORED,
 ADD CONSTRAINT workflow_run_input_shape CHECK (
   (input_stage_id IS NULL AND input_expires_at IS NULL AND input_key_id IS NULL
    AND input_remaining_us IS NULL AND input_body IS NULL AND input_answered_at IS NULL AND input_active_until IS NULL)
   OR (input_stage_id IS NOT NULL AND octet_length(input_stage_id) BETWEEN 1 AND 256
    AND input_expires_at IS NOT NULL AND isfinite(input_expires_at)
    AND input_remaining_us IS NOT NULL AND input_remaining_us > 0
    AND input_key_id IS NOT NULL AND input_key_id ~ '^sha256:[0-9a-f]{64}$'
    AND input_body IS NOT NULL AND octet_length(input_body) BETWEEN 29 AND 4380
    AND ((input_answered_at IS NULL AND input_active_until IS NULL AND state='running')
     OR (input_answered_at IS NOT NULL AND input_answered_at < input_expires_at
      AND (input_active_until IS NULL OR input_active_until > input_answered_at)))));

-- Every cancellation path, including parent shutdown, closes the pending form
-- under the same Run lock. Accepted decisions survive for exact consumer retry.
CREATE FUNCTION contractor_close_run_input() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 NEW.input_stage_id := NULL;
 NEW.input_expires_at := NULL;
 NEW.input_remaining_us := NULL;
 NEW.input_key_id := NULL;
 NEW.input_body := NULL;
 RETURN NEW;
END $$;
CREATE TRIGGER workflow_runs_close_input BEFORE UPDATE OF state ON workflow_runs
 FOR EACH ROW WHEN (OLD.awaiting_input AND NEW.state <> 'running')
 EXECUTE FUNCTION contractor_close_run_input();

CREATE FUNCTION contractor_notify_run_input() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 PERFORM contractor_append_workflow_run_lifecycle_event(NEW.run_id, 'run', NULL, NEW.state);
 RETURN NEW;
END $$;
CREATE TRIGGER workflow_runs_notify_input AFTER UPDATE OF input_stage_id, input_answered_at ON workflow_runs
 FOR EACH ROW WHEN (OLD.awaiting_input IS DISTINCT FROM NEW.awaiting_input AND OLD.state = NEW.state)
 EXECUTE FUNCTION contractor_notify_run_input();

DROP INDEX workflow_runs_claim_idx, workflow_runs_deferred_claim_idx;
CREATE INDEX workflow_runs_claim_idx ON workflow_runs
 (scheduler_lane_class,scheduler_claim_tier,updated_at,created_at,run_id)
 WHERE scheduler_claim_tier IS NOT NULL AND NOT awaiting_input;
CREATE INDEX workflow_runs_deferred_claim_idx ON workflow_runs
 (scheduler_lane_class,updated_at,created_at,run_id)
 WHERE scheduler_deferred AND scheduler_claim_tier>0 AND NOT awaiting_input;
CREATE INDEX workflow_runs_input_due_idx ON workflow_runs(scheduler_lane_class,input_expires_at,run_id) WHERE awaiting_input;
CREATE INDEX workflow_runs_input_owner_idx ON workflow_runs(owner_id) WHERE awaiting_input;
CREATE INDEX workflow_runs_input_key_idx ON workflow_runs(input_key_id) WHERE input_key_id IS NOT NULL;

-- Only the Run receipt family references the owning Run. Existing families
-- retain their original scope, constraints and deletion rules.
ALTER TABLE mutation_receipts
 ADD COLUMN run_id text GENERATED ALWAYS AS (CASE WHEN key_scope[1]='run' THEN resource_id END) STORED
 REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
 DROP CONSTRAINT mutation_receipts_family_check,
 ADD CONSTRAINT mutation_receipts_family_check CHECK (
CASE key_scope[1]
    WHEN 'audit'::text THEN ((owner_id IS NOT NULL) AND (audit_id IS NOT NULL) AND (project_id IS NULL) AND (key_scope = ARRAY['audit'::text, owner_id, operation]) AND (idempotency_key ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'::text))
    WHEN 'eval'::text THEN ((owner_id IS NOT NULL) AND (project_id IS NOT NULL) AND (audit_id IS NULL) AND (key_scope = ARRAY['eval'::text, owner_id, project_id, resource_id, operation]))
    WHEN 'runtime-management'::text THEN ((owner_id IS NULL) AND (project_id IS NULL) AND (audit_id IS NULL) AND (key_scope = ARRAY['runtime-management'::text]) AND (idempotency_key ~ '^sha256:[0-9a-f]{64}$'::text))
    WHEN 'project'::text THEN ((owner_id IS NOT NULL) AND (project_id IS NOT NULL) AND (audit_id IS NULL) AND (key_scope = ARRAY['project'::text, owner_id, project_id, resource_id, operation]) AND (idempotency_key ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'::text))
    WHEN 'configuration'::text THEN ((owner_id IS NULL) AND (project_id IS NULL) AND (audit_id IS NULL) AND (key_scope = ARRAY['configuration'::text]) AND (operation = 'configuration.publish'::text) AND (resource_id = 'managed-catalog'::text) AND (response = convert_to('{}'::text, 'UTF8'::name)) AND (idempotency_key ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'::text))
    WHEN 'run' THEN owner_id IS NOT NULL AND project_id IS NULL AND audit_id IS NULL
        AND operation='input.answer' AND key_scope=ARRAY['run',owner_id,resource_id,operation]
        AND idempotency_key ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'
    ELSE false
END);
CREATE INDEX mutation_receipts_run_idx ON mutation_receipts(run_id) WHERE run_id IS NOT NULL;

CREATE OR REPLACE FUNCTION contractor_protect_mutation_receipt() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
 IF TG_OP = 'DELETE' AND (
  OLD.key_scope[1] = 'audit'
  OR (OLD.key_scope[1] = 'run' AND NOT EXISTS (SELECT 1 FROM workflow_runs WHERE run_id=OLD.run_id))
  OR (OLD.key_scope[1] = 'eval' AND current_setting('contractor.eval_purge', true) = 'on')
  OR (OLD.key_scope[1] = 'project' AND current_setting('contractor.lifecycle_purge', true) = 'project'
   AND EXISTS (SELECT 1 FROM projects WHERE project_id=OLD.project_id AND lifecycle_state='deleting'))
 ) THEN RETURN OLD; END IF;
 RAISE EXCEPTION 'mutation receipt is immutable' USING ERRCODE = '23514';
END; $$;
