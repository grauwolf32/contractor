-- Only immutable plan inputs contribute to the series. Cases form a set,
-- while check and policy order remains significant. Keep the existing JSONB
-- encoding so current series links and cursors have identical membership.
CREATE FUNCTION contractor_eval_series_id(experiment_id text, project_id text,
    control_mode text, expected_count integer, plan_setup bytea) RETURNS text
    LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
    AS $$
    WITH frozen AS MATERIALIZED (SELECT convert_from(plan_setup,'UTF8')::jsonb AS setup)
    SELECT
   'sha256:' || encode(sha256(convert_to((CASE
     WHEN setup->'dataset'->>'revision' IS NULL OR setup ? 'source' OR NOT setup ? 'repetitions'
       OR coalesce(jsonb_array_length(setup->'caseIds'),0)=0
     THEN jsonb_build_array('single',experiment_id)
     ELSE jsonb_build_array('series',project_id,control_mode,expected_count,
       setup->'variants'->0->'kind',setup->'dataset',
       (SELECT jsonb_agg(c ORDER BY c) FROM jsonb_array_elements(setup->'caseIds') c),
       setup->'repetitions',setup->'checks',setup->'budgets',
       setup->'comparison'->'gates',setup->'comparison'->'requiredEqual',
       setup->'comparison'->'allowedDifferences')
     END)::text,'UTF8')),'hex')
    FROM frozen
$$;

-- Backfill frozen plans in the same migration. Drafts have no series key.
ALTER TABLE eval_experiments ADD COLUMN series_id text GENERATED ALWAYS AS
    (contractor_eval_series_id(experiment_id, project_id, control_mode, expected_count, plan_setup)) STORED;
