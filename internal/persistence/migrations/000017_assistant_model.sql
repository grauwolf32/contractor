-- An Assistant override chooses another deployed Worker profile, retaining
-- the Worker budget. Existing selections keep their revision and timestamp.
CREATE OR REPLACE FUNCTION contractor_valid_model_selection(default_model text, roles jsonb)
RETURNS boolean LANGUAGE sql IMMUTABLE PARALLEL SAFE
BEGIN ATOMIC
 SELECT CASE WHEN jsonb_typeof(roles) IS DISTINCT FROM 'object' THEN false
 ELSE default_model ~ '^[a-z0-9][a-z0-9.-]{0,74}$' AND NOT EXISTS (
   SELECT 1 FROM jsonb_each(contractor_valid_model_selection.roles) r
   WHERE r.key NOT IN ('planner','worker','summarizer','audit_completion_worker','assistant')
      OR jsonb_typeof(r.value) IS DISTINCT FROM 'string'
      OR (r.value #>> '{}') !~ '^[a-z0-9][a-z0-9.-]{0,74}$'
 ) END;
END;
