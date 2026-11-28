-- Report checkpoints use ordinary frozen Artifacts. Only the bounded resume
-- cursor belongs to the Audit; lifecycle exits invalidate it atomically.
ALTER TABLE audits ADD COLUMN report_progress jsonb;
ALTER TABLE audits ADD CONSTRAINT audits_report_progress_check CHECK (
 report_progress IS NULL OR (state='finalizing' AND jsonb_typeof(report_progress)='object'
 AND octet_length(report_progress::text)<=4096));
CREATE FUNCTION contractor_clear_audit_report_progress() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
 IF NEW.state <> 'finalizing' THEN NEW.report_progress := NULL; END IF;
 RETURN NEW;
END;
$$;
CREATE TRIGGER audits_clear_report_progress BEFORE UPDATE OF state ON audits
FOR EACH ROW EXECUTE FUNCTION contractor_clear_audit_report_progress();
