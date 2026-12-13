-- Charge terminal summaries once at rebuild time. The ordinary Stage summary
-- continues to describe direct work only. Existing rows get the same value.
CREATE FUNCTION contractor_stage_known_tokens(jsonb, jsonb) RETURNS bigint
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
BEGIN ATOMIC
    SELECT LEAST(
        COALESCE(($1 ->> 'totalTokens')::numeric, 0)
        + COALESCE(($2 #>> '{planner,metrics,summarizer,totalTokens}')::numeric, 0)
        + COALESCE((
            SELECT sum((worker.value #>> '{metrics,summarizer,totalTokens}')::numeric)
            FROM jsonb_each(CASE WHEN jsonb_typeof($2 -> 'workers') = 'object'
                THEN $2 -> 'workers' END) worker
        ), 0),
        9223372036854775807
    )::bigint;
END;

ALTER TABLE stage_metrics ADD COLUMN known_tokens bigint
    GENERATED ALWAYS AS (contractor_stage_known_tokens(summary, metrics)) STORED NOT NULL;
