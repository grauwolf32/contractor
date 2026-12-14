-- Fresh installations bind their validated catalog once at Server startup.
-- Existing databases require an explicit operator allocation inside this
-- migration transaction. Keep the tool limit and advance the revision once.
ALTER TABLE scheduler_settings DISABLE TRIGGER scheduler_settings_protect_mutation;
ALTER TABLE scheduler_settings ADD COLUMN model_limits jsonb,
    ADD COLUMN catalog_digest text, ADD COLUMN catalog_bound boolean NOT NULL DEFAULT false;

DO $$
DECLARE
    plan jsonb := NULLIF(current_setting('contractor.model_allocation', true),'')::jsonb;
BEGIN
    IF current_setting('contractor.fresh_install',true) = 'true' THEN
        IF plan IS NOT NULL THEN RAISE EXCEPTION 'allocation supplied for a fresh database'; END IF;
        UPDATE scheduler_settings SET model_limits='{"*":1}',
            catalog_digest='sha256:3118e25af6483bcdd3cf7e932c5e68f9c369bdfe13f44047402f8ce2435956e1';
    ELSE
        UPDATE scheduler_settings SET model_limits=plan->'modelLimits',
            catalog_digest=plan->>'catalogDigest', catalog_bound=true,
            revision=revision+1, updated_at=greatest(clock_timestamp(),updated_at+interval '1 microsecond')
        WHERE revision::text=plan->>'expectedRevision';
        IF NOT FOUND THEN RAISE EXCEPTION 'explicit model allocation at current revision required'; END IF;
    END IF;
END $$;

CREATE FUNCTION contractor_valid_model_limits(limits jsonb) RETURNS boolean
LANGUAGE sql IMMUTABLE STRICT AS $$
  SELECT CASE WHEN jsonb_typeof(limits) <> 'object' OR octet_length(limits::text)>4096 THEN false
    ELSE (SELECT count(*) BETWEEN 1 AND 32
      AND bool_and((key ~ '^[a-z0-9][a-z0-9.-]{0,74}$' OR key='*')
        AND jsonb_typeof(value)='number' AND value::text ~ '^([1-9]|[12][0-9]|3[0-2])$')
      AND (count(*)=1 OR NOT limits ? '*') FROM jsonb_each(limits)) END
$$;

ALTER TABLE scheduler_settings DROP COLUMN max_concurrent_runs,
    ALTER COLUMN model_limits SET NOT NULL, ALTER COLUMN catalog_digest SET NOT NULL,
    ADD CONSTRAINT scheduler_settings_models_check CHECK (contractor_valid_model_limits(model_limits)
       AND catalog_digest ~ '^sha256:[a-f0-9]{64}$'
       AND ((model_limits ? '*') = (catalog_digest='sha256:3118e25af6483bcdd3cf7e932c5e68f9c369bdfe13f44047402f8ce2435956e1'))
       AND (catalog_bound OR (revision=1 AND model_limits='{"*":1}' AND max_concurrent_tool_runs=2)));

CREATE OR REPLACE FUNCTION contractor_protect_scheduler_settings() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='DELETE' OR NOT NEW.catalog_bound OR NEW.singleton IS DISTINCT FROM OLD.singleton THEN
        RAISE EXCEPTION 'Scheduler settings require a bound singleton' USING ERRCODE='23514';
    END IF;
    IF NOT OLD.catalog_bound AND NEW.revision=1 AND NEW.max_concurrent_tool_runs=2
       AND NEW.updated_at=OLD.updated_at AND NOT EXISTS (
         SELECT FROM jsonb_each_text(NEW.model_limits) WHERE value <> '1') THEN
        RETURN NEW;
    END IF;
    IF (NEW.model_limits, NEW.catalog_digest, NEW.max_concurrent_tool_runs)
            IS NOT DISTINCT FROM (OLD.model_limits, OLD.catalog_digest, OLD.max_concurrent_tool_runs)
       OR NEW.revision <> OLD.revision+1 OR NEW.updated_at<=OLD.updated_at THEN
        RAISE EXCEPTION 'Scheduler settings update must be one semantic revision' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
ALTER TABLE scheduler_settings ENABLE TRIGGER scheduler_settings_protect_mutation;
