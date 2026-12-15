package evalstore

// The series key belongs to the immutable plan. Only the returned page
// needs setup bytes. Both the anchor and members must still be eligible.
const leaderboardSourceSQL = `
WITH eligible AS NOT MATERIALIZED (
 SELECT e.series_id,e.experiment_id,e.project_id,e.name,e.created_at,
        greatest(e.updated_at,q.published_at) AS updated_at,
        q.snapshot_id,q.generation
 FROM eval_experiments e JOIN eval_projection_queue q USING(experiment_id)
 WHERE e.owner_id=$1 AND e.state='finished' AND e.deletion_requested_at IS NULL
   AND e.series_id IS NOT NULL AND q.generation IS NOT NULL AND q.revision=q.published_revision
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

const leaderboardSeriesSQL = leaderboardSourceSQL + `,
members AS (SELECT * FROM eligible),
choices AS (
 SELECT DISTINCT ON (series_id) series_id,experiment_id,project_id,created_at,name,
        count(*) OVER (PARTITION BY series_id) AS size,
        max(updated_at) OVER (PARTITION BY series_id) AS last_update
 FROM members ORDER BY series_id, created_at DESC,experiment_id DESC
)` + leaderboardPageSQL + `
 selected.project_id,selected.size,selected.last_update,
 convert_from(e.plan_setup,'UTF8')::jsonb->'dataset'` + leaderboardFromSQL + leaderboardOrderSQL

const leaderboardEntriesSQL = leaderboardSourceSQL + `,
members AS (
 SELECT * FROM eligible WHERE series_id=(SELECT series_id FROM eligible WHERE experiment_id=$5)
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
