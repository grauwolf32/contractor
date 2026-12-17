package evalstore

import (
	"context"
	"encoding/json"
	"errors"
	"time"

	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/jackc/pgx/v5"
)

type DirtyMember struct {
	MemberID string
	Revision int64
}

func (s *Store) LockCollection(ctx context.Context, scope Scope, id string, claim Claim) (Experiment, error) {
	if _, err := s.project(ctx, scope, true); err != nil {
		return Experiment{}, err
	}
	e, err := s.locked(ctx, scope, id)
	if err != nil {
		return e, err
	}
	if e.DeletionRequestedAt != nil {
		return e, evaldomain.Failure("eval_project_deleting")
	}
	return e, s.checkClaim(ctx, id, claim)
}
func (s *Store) ProjectionRevision(ctx context.Context, owner, id, member string) (int64, error) {
	var revision int64
	err := s.db.QueryRow(ctx, `
SELECT p.revision
FROM eval_member_projections p
JOIN eval_experiments e USING(experiment_id)
WHERE e.owner_id = $1
    AND e.experiment_id = $2
    AND p.member_id = $3
`, owner, id, member).Scan(&revision)
	return revision, normalize(err)
}

func (s *Store) DirtyMembers(ctx context.Context, owner, id string, limit int) ([]DirtyMember, error) {
	if limit < 1 || limit > evaldomain.MaxPageSize {
		return nil, evaldomain.Failure("eval_invalid")
	}
	rows, err := s.db.Query(ctx, `
SELECT p.member_id,p.revision
FROM eval_member_projections p
JOIN eval_experiments e USING(experiment_id)
WHERE e.owner_id = $1
    AND e.experiment_id = $2
    AND p.revision <> p.projected_revision
ORDER BY p.checked_at NULLS FIRST,p.member_id
LIMIT $3
`, owner, id, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []DirtyMember{}
	for rows.Next() {
		var m DirtyMember
		if err = rows.Scan(&m.MemberID, &m.Revision); err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, rows.Err()
}
func (s *Store) ProjectMember(ctx context.Context, scope Scope, id, member string, claim Claim, revision int64, view evaldomain.MemberView, complete bool, observation json.RawMessage) error {
	if _, err := s.project(ctx, scope, true); err != nil {
		return err
	}
	e, err := s.locked(ctx, scope, id)
	if err != nil {
		return err
	}
	if err = s.checkClaim(ctx, id, claim); err != nil {
		return err
	}
	if e.DeletionRequestedAt != nil {
		return evaldomain.Failure("eval_project_deleting")
	}
	if view.Member.ID != member {
		return evaldomain.Failure("eval_member_conflict")
	}
	doc, err := json.Marshal(view)
	if err != nil {
		return err
	}
	if err = evaldomain.Validate("MemberView", doc); err != nil {
		return err
	}
	// observed_document stores these exact bytea bytes (LIM-PER-21).
	// A nil observation is SQL NULL, not an empty document.
	if observation != nil && len(observation) < 2 {
		return evaldomain.Failure("eval_invalid")
	}
	if len(observation) > evaldomain.MaxDocumentBytes {
		return evaldomain.Failure("eval_limit_exceeded")
	}
	// All dirty triggers and view publication take the queue before member
	// rows. Acquire it only after collecting evidence, so no source-Audit or
	// Artifact lock is taken while this private projection lock is held.
	var queued string
	if err := s.db.QueryRow(ctx, `SELECT experiment_id FROM eval_projection_queue
WHERE experiment_id = $1 FOR UPDATE`, id).Scan(&queued); err != nil {
		return normalize(err)
	}
	tag, err := s.db.Exec(ctx, `
UPDATE eval_member_projections
SET projected_revision = revision,document = $4,collection_complete = $5,observed_document = $6,checked_at = clock_timestamp()
WHERE experiment_id = $1
    AND member_id = $2
    AND revision = $3
`, id, member, revision, doc, complete, []byte(observation))
	if err != nil {
		return err
	}
	if tag.RowsAffected() != 1 {
		return evaldomain.Failure("eval_view_changed")
	}
	return nil
}

// RotateProjectionFailure prevents one damaged member from starving the rest.
func (s *Store) RotateProjectionFailure(ctx context.Context, owner, id, member string) error {
	_, err := s.db.Exec(ctx, `
UPDATE eval_member_projections p
SET checked_at = clock_timestamp()
FROM eval_experiments e
WHERE e.experiment_id = p.experiment_id
    AND e.owner_id = $1
    AND e.experiment_id = $2
    AND p.member_id = $3
`, owner, id, member)
	return err
}

type View struct {
	Snapshot     string
	Generation   int64
	Freshness    string
	Summary      evaldomain.Summary
	Suites       map[string]evaldomain.Summary
	PinsVerified bool
	CreatedAt    time.Time
}

func (s *Store) LatestView(ctx context.Context, owner, id string) (*View, error) {
	var v View
	var summary, suites []byte
	err := s.db.QueryRow(ctx, `
SELECT q.snapshot_id, q.generation,
    CASE WHEN q.revision = q.published_revision THEN 'current' ELSE 'stale' END,
    q.summary, q.suites, q.pins_verified, q.published_at
FROM eval_projection_queue q
JOIN eval_experiments e USING (experiment_id)
WHERE e.owner_id = $1 AND e.experiment_id = $2 AND q.generation IS NOT NULL
`, owner, id).Scan(&v.Snapshot, &v.Generation, &v.Freshness, &summary, &suites, &v.PinsVerified, &v.CreatedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if err = json.Unmarshal(summary, &v.Summary); err != nil {
		return nil, err
	}
	err = json.Unmarshal(suites, &v.Suites)
	return &v, err
}

// PublishView reads the frozen comparison only for a new, fully projected
// revision. load must use the current transaction. The queue lock keeps the
// publication atomic and a failed construction leaves the previous view intact.
func (s *Store) PublishView(ctx context.Context, scope Scope, id string, claim Claim, load func() (evaldomain.Comparison, bool, error)) error {
	e, err := s.LockCollection(ctx, scope, id, claim)
	if err != nil {
		return err
	}
	var revision, published int64
	var snapshot *string
	err = s.db.QueryRow(ctx, `
SELECT revision,published_revision,snapshot_id
FROM eval_projection_queue
WHERE experiment_id = $1
FOR UPDATE
`, id).Scan(&revision, &published, &snapshot)
	if err != nil {
		return normalize(err)
	}
	if revision == published {
		return nil
	}
	// Probe the partial dirty index after locking the queue. Even a full last
	// batch can publish immediately. Retain the document checks below.
	var pending bool
	if err = s.db.QueryRow(ctx, `
SELECT EXISTS (
    SELECT 1 FROM eval_member_projections
    WHERE experiment_id = $1 AND revision <> projected_revision
)`, id).Scan(&pending); err != nil {
		return err
	}
	if pending {
		return evaldomain.Failure("eval_not_ready")
	}
	comparison, pinsVerified, err := load()
	if err != nil {
		return err
	}
	rows, err := s.db.Query(ctx, `
SELECT m.ordinal,m.pair_id,p.member_id,p.revision,p.projected_revision,p.document,p.collection_complete
FROM eval_members m
JOIN eval_member_projections p USING(experiment_id,member_id)
WHERE m.experiment_id = $1
ORDER BY m.ordinal
LIMIT $2
`, id, evaldomain.MaxMembers+1)
	if err != nil {
		return err
	}
	members := []evaldomain.SelectedMember{}
	sides := map[string]selectedSide{}
	dirty := false
	for rows.Next() {
		var ordinal int
		var pair, member string
		var current, projected int64
		var document []byte
		var complete bool
		if err = rows.Scan(&ordinal, &pair, &member, &current, &projected, &document, &complete); err != nil {
			rows.Close()
			return err
		}
		if current != projected || document == nil {
			dirty = true
			continue
		}
		var v evaldomain.MemberView
		if err = json.Unmarshal(document, &v); err != nil {
			rows.Close()
			return err
		}
		members = append(members, evaldomain.SelectedMember{View: v, PairID: pair, CollectionComplete: complete})
		sides[v.Member.ID] = selectedSide{ordinal: ordinal, complete: complete}
	}
	err = rows.Err()
	rows.Close()
	if err != nil {
		return err
	}
	if dirty {
		return evaldomain.Failure("eval_not_ready")
	}
	if len(members) != e.Expected {
		return evaldomain.Failure("eval_member_conflict")
	}
	// BuildComparison is a pure function of this content: a dirty event that
	// changed no selected document only marks the current generation current.
	content := evaldomain.Digest(bytesOf(struct {
		ExperimentID      string
		SelectionRevision int64
		Members           []evaldomain.SelectedMember
		Comparison        evaldomain.Comparison
		Pins              bool
	}{id, e.ViewGeneration, members, comparison, pinsVerified}))
	unchanged := false
	if snapshot != nil {
		err = s.db.QueryRow(ctx, `
SELECT content_sha256 IS NOT DISTINCT FROM $3
FROM eval_projection_queue
WHERE experiment_id = $1
    AND snapshot_id = $2
`, id, *snapshot, content).Scan(&unchanged)
		if err != nil {
			return err
		}
	}
	if unchanged {
		_, err = s.db.Exec(ctx, `UPDATE eval_projection_queue SET published_revision = $2 WHERE experiment_id = $1`, id, revision)
		return err
	}
	comparisonView, err := evaldomain.BuildComparison(members, comparison, pinsVerified)
	if err != nil {
		return err
	}
	// The source revision makes evidence invalidation/recovery a new snapshot,
	// even when the recovered selected documents equal an earlier generation.
	newSnapshot := "view-" + evaldomain.Digest(bytesOf(struct {
		Content        string
		SourceRevision int64
	}{content, revision}))[7:]
	var generation int64
	var publishedAt time.Time
	if err = s.db.QueryRow(ctx, `
UPDATE eval_projection_queue
SET generation = COALESCE(generation, 0) + 1, snapshot_id = $2, published_revision = $3,
    summary = $4, suites = $5, pins_verified = $6, content_sha256 = $7, published_at = clock_timestamp()
WHERE experiment_id = $1
RETURNING generation, published_at
`, id, newSnapshot, revision, bytesOf(comparisonView.Summary), bytesOf(comparisonView.Suites), pinsVerified, content,
	).Scan(&generation, &publishedAt); err != nil {
		return err
	}
	if err = s.projectComparison(ctx, id, generation, comparisonView, sides, pinsVerified); err != nil {
		return err
	}
	if e.StartedAt != nil {
		_, err = s.db.Exec(ctx, `
INSERT INTO eval_progress_observations(experiment_id, counts, observed_at)
VALUES($1,$2,$3)
`, id, bytesOf(map[string]any{"a": comparisonView.Summary.Counts[comparison.Baseline].Terminal, "b": comparisonView.Summary.Counts[comparison.Candidate].Terminal, "suites": comparisonView.Suites}), publishedAt)
		if err != nil {
			return err
		}
	}
	// Readers resolve the queue's snapshot inside one snapshot transaction, so
	// no reader can reach a superseded generation once this commit is visible.
	for _, table := range []string{"eval_view_pairs", "eval_view_charts"} {
		if _, err = s.db.Exec(ctx, `DELETE FROM `+table+` WHERE experiment_id = $1 AND generation <> $2`, id, generation); err != nil {
			return err
		}
	}
	return nil
}
