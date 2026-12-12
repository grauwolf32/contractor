-- A CHECK accepts SQL NULL. An occupied lease must have both timestamps
-- before comparing them. Reject incomplete stored rows during the upgrade.
ALTER TABLE audit_controller_claims
    DROP CONSTRAINT audit_controller_claim_shape,
    ADD CONSTRAINT audit_controller_claim_shape CHECK (
        (holder_id IS NULL AND claimed_at IS NULL AND expires_at IS NULL) OR
        (holder_id IS NOT NULL AND claimed_at IS NOT NULL AND expires_at IS NOT NULL
            AND expires_at > claimed_at));

ALTER TABLE eval_controller_claims
    DROP CONSTRAINT eval_controller_claim_shape,
    ADD CONSTRAINT eval_controller_claim_shape CHECK (
        (holder_id IS NULL AND claimed_at IS NULL AND expires_at IS NULL) OR
        (holder_id IS NOT NULL AND claimed_at IS NOT NULL AND expires_at IS NOT NULL
            AND expires_at > claimed_at));

ALTER TABLE projects
    DROP CONSTRAINT projects_deletion_shape,
    ADD CONSTRAINT projects_deletion_shape CHECK (
        (lifecycle_state = 'active' AND deletion_phase IS NULL
            AND deletion_requested_at IS NULL AND deletion_claim_id IS NULL) OR
        (lifecycle_state = 'deleting' AND deletion_phase IS NOT NULL AND deletion_requested_at IS NOT NULL)),
    ADD CONSTRAINT projects_deletion_claim_shape CHECK (
        (deletion_claim_id IS NULL AND deletion_claimed_at IS NULL AND deletion_claim_expires_at IS NULL) OR
        (deletion_claim_id IS NOT NULL AND deletion_claimed_at IS NOT NULL AND deletion_claim_expires_at IS NOT NULL
            AND deletion_claim_expires_at > deletion_claimed_at));

ALTER TABLE workflow_runs
    DROP CONSTRAINT workflow_run_claim_shape,
    ADD CONSTRAINT workflow_run_claim_shape CHECK (
        (scheduler_claim_id IS NULL AND scheduler_claimed_at IS NULL AND scheduler_claim_expires_at IS NULL) OR
        (scheduler_claim_id IS NOT NULL AND btrim(scheduler_claim_id) <> ''
            AND scheduler_claimed_at IS NOT NULL AND scheduler_claim_expires_at IS NOT NULL
            AND scheduler_claim_expires_at > scheduler_claimed_at)),
    ADD CONSTRAINT workflow_runs_request_pair CHECK (
        (request_idempotency_key IS NULL) = (request_digest IS NULL));

-- History eviction probes by exact target, including unrelated namespaces.
-- Unpublished outputs have no target revision. Run reads use the primary key.
CREATE INDEX workflow_run_output_publications_target_revision_idx
    ON workflow_run_output_publications (project_id, target_namespace, target_name, target_revision, target_scope_kind)
    WHERE target_revision IS NOT NULL;
DROP INDEX workflow_run_output_publications_project_idx;

-- A dataset statement and an experiment statement invalidate the same
-- collection keys. Reuse the DISTINCT, ordered transition-table upsert.
DROP TRIGGER eval_datasets_collection ON eval_dataset_revisions;
DROP FUNCTION contractor_eval_collection_changed();
CREATE TRIGGER eval_datasets_collection_insert AFTER INSERT ON eval_dataset_revisions
    REFERENCING NEW TABLE AS changed_experiments
    FOR EACH STATEMENT EXECUTE FUNCTION contractor_eval_collections_changed();
CREATE TRIGGER eval_datasets_collection AFTER DELETE ON eval_dataset_revisions
    REFERENCING OLD TABLE AS changed_experiments
    FOR EACH STATEMENT EXECUTE FUNCTION contractor_eval_collections_changed();
