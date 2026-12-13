package pgstore

import (
	"context"
	"errors"
	"math"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

// GetWorkspace reads the workspace summary of an owner's Audit in one
// statement.
func (s *QueryStore) GetWorkspace(ctx context.Context, ownerID, auditID string) (auditstore.WorkspaceSummary, error) {
	if !auditstore.ValidFindingIdentity(ownerID, 256) || !auditstore.ValidFindingIdentity(auditID, 256) {
		return auditstore.WorkspaceSummary{}, auditstore.ErrInvalid
	}
	var result auditstore.WorkspaceSummary
	err := s.db.QueryRow(ctx, getWorkspaceSQL, ownerID, auditID).Scan(
		&result.AuditID, &result.AuditRevision, &result.AsOf, &result.Iteration, &result.ExecutionState, &result.OutstandingRuns,
		&result.TotalTasks, &result.CompletedTasks, &result.Gaps, &result.PendingTasks, &result.Findings, &result.NeedsReviewFindings)
	if errors.Is(err, pgx.ErrNoRows) {
		return auditstore.WorkspaceSummary{}, auditstore.ErrNotFound
	}
	return result, err
}

// ListEventsPage reads one page of an owner's Audit events, newest first,
// in one read-only snapshot. It returns the sequence the page is frozen
// through: the caller's continuation pin, or the Audit's last event. Events
// are numbered without gaps (AUD-R223), so that sequence is also the number
// of events in the prefix, and a page reads at most p.Limit events and no
// count.
func (s *QueryStore) ListEventsPage(
	ctx context.Context, p auditstore.EventListParams,
) (uint64, []auditstore.Event, error) {
	if !auditstore.ValidFindingIdentity(p.OwnerID, 256) || validateID("auditID", p.AuditID) != nil ||
		!pagelimit.ValidFetch(p.Limit) ||
		(p.ThroughSequence == nil) != (p.BeforeSequence == nil) ||
		(p.ThroughSequence != nil && (*p.ThroughSequence > math.MaxInt64 ||
			*p.BeforeSequence == 0 || *p.BeforeSequence > *p.ThroughSequence)) {
		return 0, nil, auditstore.ErrInvalid
	}
	var through uint64
	var events []auditstore.Event
	err := persistencepostgres.Within(ctx, s.db, snapshotTransaction, func(tx pgx.Tx) error {
		var last int64
		err := tx.QueryRow(ctx, `
SELECT next_event_sequence - 1 FROM audits
WHERE owner_id = $1 AND audit_id = $2`, p.OwnerID, p.AuditID).Scan(&last)
		if errors.Is(err, pgx.ErrNoRows) {
			return auditstore.ErrNotFound
		}
		if err != nil {
			return err
		}
		if last < 0 {
			return errors.New("stored Audit event sequence is invalid")
		}
		through = uint64(last)
		if p.ThroughSequence != nil {
			if *p.ThroughSequence > through {
				return auditstore.ErrInvalid
			}
			through = *p.ThroughSequence
			// A continuation is positive and at most through. Keep the
			// frozen total, but seek directly to the next inclusive key.
			last = int64(*p.BeforeSequence - 1)
		}
		rows, err := tx.Query(ctx, listEventsBeforeSQL, p.AuditID, last, p.Limit)
		if err != nil {
			return err
		}
		defer rows.Close()
		events = make([]auditstore.Event, 0, p.Limit)
		for rows.Next() {
			var event auditstore.Event
			if err := rows.Scan(&event.AuditID, &event.Sequence, &event.Kind, &event.EntityID,
				&event.EntityRevision, &event.Summary, &event.CreatedAt); err != nil {
				return err
			}
			events = append(events, event)
		}
		return rows.Err()
	})
	if err != nil {
		return 0, nil, err
	}
	return through, events, nil
}
