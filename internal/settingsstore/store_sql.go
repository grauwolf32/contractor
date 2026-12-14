package settingsstore

// Lock before comparing so a concurrent identical write cannot succeed under
// a stale revision. Equal values return the original row without an UPDATE.
const updateSchedulerSettingsSQL = `
WITH old AS MATERIALIZED (
 SELECT * FROM scheduler_settings
 WHERE singleton AND revision=$2::numeric AND catalog_digest=$4
   AND model_limits ?& ARRAY(SELECT jsonb_object_keys($1::jsonb))
   AND $1::jsonb ?& ARRAY(SELECT jsonb_object_keys(model_limits))
 FOR UPDATE
), changed AS (
 UPDATE scheduler_settings s
 SET model_limits=$1, max_concurrent_tool_runs=$3, catalog_bound=true,
     revision=s.revision+1, updated_at=greatest(clock_timestamp(),s.updated_at+interval '1 microsecond')
 FROM old WHERE s.singleton AND s.revision=old.revision
   AND (old.model_limits<>$1 OR old.max_concurrent_tool_runs<>$3)
 RETURNING s.model_limits,s.catalog_digest,s.max_concurrent_tool_runs,s.revision::text,s.updated_at
)
SELECT * FROM changed UNION ALL
SELECT model_limits,catalog_digest,max_concurrent_tool_runs,revision::text,updated_at
 FROM old WHERE model_limits=$1 AND max_concurrent_tool_runs=$3`
