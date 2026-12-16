package postgres_test

// Seed distinct series with tied cursor times.
// The deferred matrix constraint needs one stored member per experiment.
const evalSeriesFixtureSQL = `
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
