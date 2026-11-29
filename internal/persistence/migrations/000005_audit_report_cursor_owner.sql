-- Lifecycle writers clear their cursor in the same state-changing statement.
-- Keep BEFORE UPDATE triggers observational so UPDATE OF guards cannot be bypassed.
DROP TRIGGER audits_clear_report_progress ON audits;
DROP FUNCTION contractor_clear_audit_report_progress();
