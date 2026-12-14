package findinghistory

// Only one typed payload column is populated. The private snapshot and
// submission provenance never participate in a public history page.
const insertSQL = `
INSERT INTO finding_source_history (
 project_id,receipt_id,history_id,kind,run_id,audit_id,launch,workflow,
 execution,operations,imported,direct,edit,artifact,logical_key,
 provenance,source_count,source_bytes
) VALUES (
 $1,$2,$3,$4,NULLIF($5,''),NULLIF($6,''),$7,$8,$9,$10,$11,$12,$13,$14,
 NULLIF($15,''),$16,$17,$18
)`

const publicColumns = `h.history_id,h.kind,h.receipt_id,coalesce(h.run_id,''),coalesce(h.audit_id,''),
 h.created_at,coalesce(h.logical_key,''),coalesce(h.launch,h.execution,h.operations,h.imported,h.direct,h.edit,h.artifact)`

// Select at most 65 fixed-size keys before fetching any projected details.
// One extra row can cross the byte threshold and acts as a cursor sentinel.
const pageSQL = `
WITH candidates AS MATERIALIZED (
 SELECT history_id,detail_bytes
 FROM finding_source_history
 WHERE project_id=$1 AND receipt_id=$2 AND history_id > $3
 ORDER BY history_id LIMIT $4
), ranked AS (
 SELECT history_id, sum(detail_bytes + 1024) OVER (ORDER BY history_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS before
 FROM candidates
)
SELECT ` + publicColumns + `, coalesce(before,0)+h.detail_bytes+1024 > 1044480
 FROM ranked CROSS JOIN LATERAL (
  SELECT * FROM finding_source_history f
   WHERE f.project_id=$1 AND f.receipt_id=$2 AND f.history_id=ranked.history_id LIMIT 1
 ) h WHERE coalesce(before,0)<=1044480
 ORDER BY h.history_id`

const getSQL = `SELECT ` + publicColumns + `, h.workflow
 FROM finding_source_history h
 WHERE h.project_id=$1 AND h.receipt_id=$2 AND h.history_id=$3`

// A single indexed Run window enforces both the row and metadata budgets
// before loading any accepted result links, even on a corrupt store.
const resultsSQL = `
WITH candidates AS MATERIALIZED (
 SELECT history_id,detail_bytes+octet_length(provenance)+octet_length(logical_key)+512 AS cost
 FROM finding_source_history
 WHERE project_id=$1 AND receipt_id=$2 AND run_id=$3 AND logical_key IS NOT NULL
 ORDER BY history_id LIMIT 257
), ranked AS (
 SELECT history_id, sum(cost) OVER (ORDER BY history_id) AS bytes,
 sum(cost) OVER (ORDER BY history_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS before
 FROM candidates
)
SELECT ` + publicColumns + `, h.provenance,h.source_count,h.source_bytes,ranked.bytes
 FROM ranked CROSS JOIN LATERAL (
  SELECT * FROM finding_source_history f
   WHERE f.project_id=$1 AND f.receipt_id=$2 AND f.history_id=ranked.history_id LIMIT 1
 ) h WHERE coalesce(before,0)<=8388608
 ORDER BY h.history_id`

const resultKeySQL = `SELECT ` + publicColumns + `, h.provenance,h.source_count,h.source_bytes,0
 FROM finding_source_history h
 WHERE h.project_id=$1 AND h.receipt_id=$2 AND h.run_id=$3 AND h.logical_key=$4`

// Only a judgment of the selected source can authorize a retest. Match
// the exact immutable result revision, never the digest or latest generation.
const baselineSQL = `SELECT ` + publicColumns + `, h.provenance,h.source_count,h.source_bytes,0
 FROM finding_source_history h
 WHERE h.project_id=$1 AND h.receipt_id=$2 AND h.kind='judgment'
 AND h.artifact->'ref'=$3::jsonb`
