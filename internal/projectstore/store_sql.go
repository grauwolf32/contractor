package projectstore

// SQL statements for store.go.

// Project membership uses indexed existence probes, including observations
// retained after Run deletion. A new empty Project stays in everyday work.
func projectActivitySQL(eval string) string {
	return `(EXISTS (SELECT 1 FROM workflow_runs r WHERE r.project_id=projects.project_id
          AND contractor_eval_labels(r.metadata_labels)=` + eval + `)
       OR EXISTS (SELECT 1 FROM audits a WHERE a.project_id=projects.project_id
          AND contractor_eval_labels(coalesce(a.baseline_snapshot->'labels',a.input_selection->'labels'))=` + eval + `)
       OR EXISTS (SELECT 1 FROM project_finding_sources s WHERE s.project_id=projects.project_id
          AND (s.eval_context IS NOT NULL)=` + eval + `))`
}

// Each kind has its own created order in projects_owner_kind_created_idx.
// A mixed page merges two disjoint ordered streams. Apply visibility before
// each branch limit so hidden Eval workspaces consume no page slots.
var listProjectsSQL = `
SELECT * FROM (
    (` + projectKindPageSQL(KindProject) + `)
    UNION ALL
    (` + projectKindPageSQL(KindEvaluation) + `)
) AS visible
ORDER BY created_at DESC, project_id DESC
LIMIT $5`

// kind is one of the two constants above. $2 selects a single branch or,
// when NULL, both. The cursor is an index condition even in generic plans.
func projectKindPageSQL(kind Kind) string {
	return `
SELECT project_id, owner_id, kind, name, description,
       http_target_url, http_target_credential_id, http_target_credential_kind, active_checks, model_id,
       lifecycle_state, deletion_phase, deletion_requested_at,
       revision, created_at, updated_at
FROM projects
WHERE owner_id = $1
  AND kind = '` + string(kind) + `' AND ($2::text IS NULL OR $2 = '` + string(kind) + `')
  AND CASE
        WHEN kind='evaluation' THEN NOT $6::boolean
        WHEN contractor_managed_eval_project(owner_id,project_id) THEN $6
        WHEN $6 THEN ` + projectActivitySQL("true") + `
        ELSE ` + projectActivitySQL("false") + ` OR NOT ` + projectActivitySQL("true") + `
      END
  AND (created_at, project_id) < (COALESCE($3::timestamptz, 'infinity'), $4)
ORDER BY created_at DESC, project_id DESC
LIMIT $5`
}

// updateProjectSQL replaces a project's name, description and HTTP target
// under CAS on revision ($8), only while lifecycle_state is 'active'. It bumps
// the revision and a strictly increasing updated_at and returns the new row; no
// row means missing, deleting or stale, which the caller then resolves.
// Used by PostgresStore.Update.
const projectUpdateChangedSQL = `ROW(name, description, http_target_url, http_target_credential_id, http_target_credential_kind, active_checks, model_id)
 IS DISTINCT FROM ROW($1::text, $2::text, $3::text, $4::text, $5::text, COALESCE($9::text, active_checks), CASE WHEN $10 THEN $11::text ELSE model_id END)`

var updateProjectSQL = `
UPDATE projects
SET name = $1, description = $2, active_checks = COALESCE($9, active_checks),
    model_id = CASE WHEN $10 THEN $11 ELSE model_id END,
    http_target_url = $3, http_target_credential_id = $4, http_target_credential_kind = $5,
    revision = revision + CASE WHEN ` + projectUpdateChangedSQL + ` THEN 1 ELSE 0 END,
    updated_at = CASE WHEN ` + projectUpdateChangedSQL + `
      THEN GREATEST(clock_timestamp(), updated_at + interval '1 microsecond') ELSE updated_at END
WHERE owner_id = $6 AND project_id = $7 AND revision = $8 AND (NOT $10 OR kind='project')
  AND lifecycle_state = 'active'
RETURNING project_id, owner_id, kind, name, description,
          http_target_url, http_target_credential_id, http_target_credential_kind, active_checks, model_id,
          lifecycle_state, deletion_phase, deletion_requested_at,
          revision, created_at, updated_at`

// beginProjectDeletionSQL moves an active project at expected revision $3 to
// lifecycle_state 'deleting' with deletion_phase 'cancelling', stamps
// deletion_requested_at and bumps the revision, fencing further updates. It
// returns the new row; on no row the caller re-reads the project to tell an
// idempotent retry from a stale revision. Used by PostgresStore.BeginDeletion.
var beginProjectDeletionSQL = `
UPDATE projects
SET lifecycle_state = 'deleting',
    deletion_phase = 'cancelling',
    deletion_requested_at = clock_timestamp(),
    revision = revision + 1,
    updated_at = GREATEST(clock_timestamp(), updated_at + interval '1 microsecond')
WHERE owner_id = $1 AND project_id = $2 AND revision = $3
  AND lifecycle_state = 'active'
RETURNING project_id, owner_id, kind, name, description,
          http_target_url, http_target_credential_id, http_target_credential_kind, active_checks, model_id,
          lifecycle_state, deletion_phase, deletion_requested_at,
          revision, created_at, updated_at`
