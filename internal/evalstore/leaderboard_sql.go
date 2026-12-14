package evalstore

// Group frozen setups, never names, selectors or just a matching dataset ID.
// Case selection is a set. Array order elsewhere (checks and grading policy)
// remains significant, as in the original comparison. A portable plan cannot
// prove case identity across experiments, so its group is a singleton.
const leaderboardSourceSQL = `
WITH source AS (
 SELECT e.experiment_id,e.project_id,e.name,e.control_mode,e.expected_count,e.created_at,
        greatest(e.updated_at,q.published_at) AS updated_at,
        frozen.setup,
        q.snapshot_id,q.generation
 FROM eval_experiments e JOIN eval_projection_queue q USING(experiment_id)
 -- Parse each frozen setup once even when Postgres inlines the CTE.
 CROSS JOIN LATERAL (SELECT convert_from(e.plan_setup,'UTF8')::jsonb AS setup OFFSET 0) frozen
 WHERE e.owner_id=$1 AND e.state='finished' AND e.deletion_requested_at IS NULL
   AND q.generation IS NOT NULL AND q.revision=q.published_revision
`

const leaderboardGroupsSQL = `
), grouped AS MATERIALIZED (
 SELECT experiment_id,project_id,name,created_at,updated_at,snapshot_id,generation,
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
     END)::text,'UTF8')),'hex') AS series_id
 FROM source
)`

// A page is one statement. The cursor fingerprints the ordered membership
// and published snapshots, including transitions to or from a stale view.
// Only the page itself reads the pair and price projections.
const leaderboardPageSQL = `,
fence AS (
 SELECT encode(sha256(convert_to(coalesce(string_agg(
    jsonb_build_array(experiment_id,snapshot_id,generation)::text,','
    ORDER BY created_at DESC,experiment_id DESC),''),'UTF8')),'hex') AS token
 FROM members
), page AS MATERIALIZED (
 SELECT *,count(*) OVER () > $4 AS more FROM (
   SELECT * FROM choices WHERE $2::timestamptz IS NULL OR (created_at,experiment_id)<($2,$3)
   ORDER BY created_at DESC,experiment_id DESC LIMIT $4+1
 ) lookahead ORDER BY created_at DESC,experiment_id DESC LIMIT $4
)
SELECT fence.token,selected.series_id,selected.experiment_id,selected.created_at,
       selected.more,selected.name,`

const leaderboardFromSQL = `
 FROM fence LEFT JOIN page selected ON true
 LEFT JOIN eval_experiments e ON e.owner_id=$1 AND e.experiment_id=selected.experiment_id`

const leaderboardOrderSQL = `
 ORDER BY selected.created_at DESC,selected.experiment_id DESC`

const leaderboardSeriesSQL = leaderboardSourceSQL + leaderboardGroupsSQL + `,
members AS (SELECT * FROM grouped),
choices AS (
 SELECT DISTINCT ON (series_id) series_id,experiment_id,project_id,created_at,name,
        count(*) OVER (PARTITION BY series_id) AS size,
        max(updated_at) OVER (PARTITION BY series_id) AS last_update
 FROM members ORDER BY series_id, created_at DESC,experiment_id DESC
)` + leaderboardPageSQL + `
 selected.project_id,selected.size,selected.last_update,
 convert_from(e.plan_setup,'UTF8')::jsonb->'dataset'` + leaderboardFromSQL + leaderboardOrderSQL

const leaderboardEntriesSQL = leaderboardSourceSQL + `
 AND (e.project_id,e.expected_count,e.control_mode) = (
   SELECT project_id,expected_count,control_mode FROM eval_experiments WHERE owner_id=$1 AND experiment_id=$5
 )` + leaderboardGroupsSQL + `,
members AS (
 SELECT * FROM grouped WHERE series_id=(SELECT series_id FROM grouped WHERE experiment_id=$5)
), choices AS (SELECT * FROM members)` + leaderboardPageSQL + `
 selected.snapshot_id,
 (SELECT jsonb_agg(jsonb_build_object('id',v->'id','selector',v->'selector'))
  FROM jsonb_array_elements(convert_from(e.plan_setup,'UTF8')::jsonb->'variants') v),
 convert_from(q.summary,'UTF8')::jsonb->'counts',metric.stats` + leaderboardFromSQL + `
 LEFT JOIN eval_projection_queue q ON q.experiment_id=selected.experiment_id
 LEFT JOIN LATERAL (
 WITH metric_source AS (SELECT selected.experiment_id,selected.generation),
 ` + efficiencyCTE + `
 SELECT jsonb_build_object('suiteId','',` + efficiencyTotals + `
 ) metric ON true
 WHERE EXISTS (SELECT 1 FROM eval_experiments WHERE owner_id=$1 AND experiment_id=$5)
` + leaderboardOrderSQL
