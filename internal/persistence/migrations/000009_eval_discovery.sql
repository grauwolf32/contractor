-- Labels classify work for discovery only. They never authorize access.
CREATE FUNCTION contractor_eval_labels(labels jsonb) RETURNS boolean
LANGUAGE sql IMMUTABLE PARALLEL SAFE
RETURN coalesce(labels->>'purpose' = 'eval', false);

CREATE FUNCTION contractor_managed_eval_project(p_owner text, p_project text) RETURNS boolean
LANGUAGE sql STABLE AS $$
    SELECT EXISTS (
        SELECT 1 FROM eval_submissions s
        JOIN eval_experiments e USING (experiment_id)
        WHERE s.execution_project_id = p_project AND e.owner_id = p_owner
    )
$$;

-- Freeze only the four discovery dimensions, never the entire Run label map.
-- A registered execution Project outranks any self-reported labels.
CREATE FUNCTION contractor_finding_eval_context(p_owner text, p_project text, p_run text, p_audit text)
RETURNS jsonb LANGUAGE sql STABLE AS $$
    SELECT coalesce(
        (SELECT jsonb_build_object('managed',true,'evalId',s.experiment_id,
            'variant',m.variant_id,'caseId',m.case_id,'sample',m.sample::text)
         FROM eval_submissions s JOIN eval_experiments e USING(experiment_id)
         JOIN eval_members m USING(experiment_id,member_id)
         WHERE s.execution_project_id=p_project AND e.owner_id=p_owner),
        (SELECT jsonb_build_object('managed',false,'evalId',coalesce(labels->>'eval.id',''),
            'variant',coalesce(labels->>'eval.leg',''),'caseId',coalesce(labels->>'eval.case',''),
            'sample',coalesce(labels->>'eval.sample',''))
         FROM (
             SELECT coalesce(
                 (SELECT metadata_labels FROM workflow_runs
                  WHERE run_id=p_run AND project_id=p_project AND owner_id=p_owner),
                 (SELECT coalesce(baseline_snapshot->'labels',input_selection->'labels') FROM audits
                  WHERE audit_id=p_audit AND project_id=p_project AND owner_id=p_owner)
             ) AS labels
         ) AS origin WHERE contractor_eval_labels(labels))
    )
$$;

ALTER TABLE project_finding_sources ADD COLUMN eval_context jsonb, ADD COLUMN eval_owner_id text;
-- The enclosing migration holds the table's exclusive DDL lock through commit.
ALTER TABLE project_finding_sources DISABLE TRIGGER project_finding_sources_immutable;
WITH attribution AS MATERIALIZED (
    SELECT r.receipt_id,r.owner_id,contractor_finding_eval_context(r.owner_id,r.project_id,r.run_id,r.audit_id) AS context
    FROM project_finding_sources s JOIN finding_proposal_receipts r USING(receipt_id, project_id)
)
UPDATE project_finding_sources s SET eval_context=a.context, eval_owner_id=a.owner_id
FROM attribution a WHERE a.receipt_id=s.receipt_id AND a.context IS NOT NULL;
ALTER TABLE project_finding_sources ENABLE TRIGGER project_finding_sources_immutable;
ALTER TABLE project_finding_sources ADD CONSTRAINT project_finding_source_eval_shape
    CHECK ((eval_context IS NULL) = (eval_owner_id IS NULL));

CREATE FUNCTION contractor_set_finding_eval_context() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    SELECT r.owner_id, contractor_finding_eval_context(r.owner_id,r.project_id,r.run_id,r.audit_id)
    INTO STRICT NEW.eval_owner_id, NEW.eval_context FROM finding_proposal_receipts r
    WHERE r.receipt_id=NEW.receipt_id AND r.project_id=NEW.project_id;
    IF NEW.eval_context IS NULL THEN NEW.eval_owner_id := NULL; END IF;
    RETURN NEW;
END
$$;
CREATE TRIGGER project_finding_sources_eval BEFORE INSERT ON project_finding_sources
    FOR EACH ROW EXECUTE FUNCTION contractor_set_finding_eval_context();

-- A mixed finding has both kinds of source. Each probe can seek directly to
-- one row, independent of the number of receipts the Finding has accumulated.
CREATE INDEX project_finding_sources_eval_page_idx ON project_finding_sources
    (eval_owner_id, created_at DESC, receipt_id COLLATE "C" DESC) WHERE eval_owner_id IS NOT NULL;
CREATE INDEX project_finding_sources_experiment_page_idx ON project_finding_sources
    (eval_owner_id, (eval_context->>'evalId'), created_at DESC, receipt_id COLLATE "C" DESC)
    WHERE eval_owner_id IS NOT NULL;
CREATE INDEX project_finding_sources_activity_idx ON project_finding_sources
    (project_id, (eval_context IS NOT NULL), finding_id);
CREATE INDEX workflow_runs_activity_idx ON workflow_runs
    (project_id, contractor_eval_labels(metadata_labels));
CREATE INDEX audits_activity_idx ON audits
    (project_id, contractor_eval_labels(coalesce(baseline_snapshot->'labels',input_selection->'labels')));
