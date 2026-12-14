-- Optional Run accounting shares the lock, ownership and retention of the
-- existing cumulative cost and participant receipts. No independent journal.
ALTER TABLE workflow_runs ADD COLUMN token_budget jsonb
    CHECK (token_budget IS NULL OR jsonb_typeof(token_budget) = 'object');
ALTER TABLE stage_executions ADD COLUMN planner_token_reservation jsonb
    CHECK (planner_token_reservation IS NULL OR jsonb_typeof(planner_token_reservation) = 'object');
ALTER TABLE stage_allocations ADD COLUMN token_reservation jsonb
    CHECK (token_reservation IS NULL OR jsonb_typeof(token_reservation) = 'object');
