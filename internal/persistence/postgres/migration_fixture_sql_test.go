package postgres_test

// These fixtures run before the Project store's model_id column exists.
const migrationProjectSQL = `INSERT INTO projects(project_id, owner_id, kind, name, request_idempotency_key, request_digest)
VALUES ($1, 'purge-owner', 'project', $1, 'create', $2)`

// Seed pre-migration sources for both the Finding history and Project recovery tests.
const migrationReceiptSQL = `INSERT INTO finding_proposal_receipts (
    receipt_id, proposal_id, allocation_id, runtime_agent_id,
    runtime_instance_id, stage_execution_id, logical_agent_name,
    invocation_id, submission_id, client_key, request_digest,
    run_id, owner_id, project_id,
    workflow_name, workflow_version, workflow_schema_version,
    workflow_configuration_ref, workflow_closure_digest,
    proposal_ref, proposal_digest, proposal_media_type,
    proposal_size_bytes, evidence, report_projection
, checks_projection)
SELECT $1 || '-' || lpad(n::text, 4, '0'), $1 || '-proposal-' || n, $1 || '-allocation',
       'runtime', 'instance', 'stage', 'worker', 'invocation', $1 || '-submission-' || n,
       'candidate-' || n, 'sha256:' || repeat('a', 64), $1 || '-run', 'purge-owner', $2,
       'finding-source', '1', 'contractor/v1alpha1', '{"name":"finding-source","version":"1"}'::jsonb,
       'sha256:' || repeat('b', 64),
       jsonb_build_object('namespace', 'findings', 'name', 'candidate-' || n, 'revision', 'r1'),
       'sha256:' || repeat('c', 64), 'application/json', 128, '[]'::jsonb,
       '{"description":"Test finding ' || n || '.","limitations":[],"preconditions":[],"severity_suggestion":"","standard_refs":[],"subject":null,"title":"Test finding."}', json_build_object('schema','contractor.audit.finding-checks-projection.v1','proposal_digest',('sha256:' || repeat('c', 64))::text,'size_bytes',(128)::bigint,'discarded',false,'subject',NULL,'limitations',NULL,'checks','[]'::json)
  FROM generate_series(1, $3::integer) AS n`

// Keep the pre-series schema independent of the current experiment writer.
// The deferred matrix constraint needs one stored member per experiment.
const migrationEvalSeriesSQL = `
INSERT INTO projects(project_id,owner_id,kind,name,request_idempotency_key,request_digest)
 VALUES ('project','owner','evaluation','Eval','create','sha256:'||repeat('a',64));
INSERT INTO eval_experiments(experiment_id,owner_id,project_id,portable_id,control_mode,name,state,max_in_flight,wall_ms)
 VALUES ('draft','owner','project','draft','server','Draft','draft',1,1000);
INSERT INTO eval_experiments(experiment_id,owner_id,project_id,portable_id,control_mode,name,state,
 expected_count,max_in_flight,wall_ms,plan_kind,plan_document,plan_sha256,plan_setup,plan_created_at,created_at)
 SELECT CASE WHEN i=1 THEN 'one' ELSE 'exp-'||i END,'owner','project','plan-'||i,'external','Eval','finished',
 1,1,1000,'ExternalRegistration','{}','sha256:'||repeat('a',64),
 convert_to(jsonb_build_object('dataset',jsonb_build_object('id','cases','revision','r'||i),
 'caseIds',jsonb_build_array('z','a'),'variants',jsonb_build_array(jsonb_build_object('kind','run')),
 'repetitions',1)::text,'UTF8'),now(),now() FROM generate_series(1,1000) i;
INSERT INTO eval_members(experiment_id,member_id,pair_id,ordinal,suite_id,case_id,sample,variant_id,
 case_sha256,binding_sha256,eligibility,execution_kind,recipe,submission_key)
 SELECT experiment_id,repeat('a',64),repeat('b',64),0,'suite','a',1,'a',
 'sha256:'||repeat('a',64),'sha256:'||repeat('b',64),'eligible','run','{}',experiment_id
 FROM eval_experiments WHERE state='finished';
UPDATE eval_projection_queue SET published_revision=revision, snapshot_id='view-'||experiment_id,
 generation=1,summary='{}',suites='{}',pins_verified=true,published_at=now()`
