-- Sparse executable closures for offline model inventory changes. Retained
-- terminal history is never read by the transfer.
CREATE INDEX workflow_runs_model_preflight_idx ON workflow_runs(run_id)
 WHERE state IN ('initializing','pending','running','waiting','cancelling');
CREATE INDEX audits_model_preflight_idx ON audits(audit_id)
 WHERE state IN ('draft','active','paused','finalizing','cancelling');
CREATE INDEX eval_experiments_model_preflight_idx ON eval_experiments(experiment_id)
 WHERE control_mode='server' AND plan_document IS NOT NULL AND state NOT IN ('finished','cancelled');
CREATE INDEX projects_model_preflight_idx ON projects(model_id)
 WHERE model_id IS NOT NULL;
