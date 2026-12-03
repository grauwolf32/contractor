package pgstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

const (
	reportPageEntries  = pagelimit.MaxRows
	reportPageBytes    = 8 << 20
	reportMachineBytes = auditstore.MaxReportMachineBytes
	reportFindings     = 100000
	reportPages        = 4096
	reportRebuilds     = 32
)

var errReportInvalid = errors.New("Audit report input is invalid or exceeds report limits")
var errReportBudget = errors.New("Audit report cumulative preparation budget is exhausted")

type reportProgress struct {
	AuditRevision   uint64 `json:"auditRevision" strictjson:"required"`
	ProjectRevision uint64 `json:"projectRevision" strictjson:"required"`
	Phase           string `json:"phase" strictjson:"required"`
	AfterTask       int    `json:"afterTask" strictjson:"required"`
	AfterID         string `json:"afterId" strictjson:"required"`
	Pages           int    `json:"pages" strictjson:"required"`
	Bytes           int    `json:"bytes" strictjson:"required"`
	Findings        int    `json:"findings" strictjson:"required"`
	Rebuilds        int    `json:"rebuilds" strictjson:"required"`
	TotalPages      int    `json:"totalPages" strictjson:"required"`
	TotalBytes      int    `json:"totalBytes" strictjson:"required"`
}

// FinalizeReport records at most 32 separately committed checkpoints per pass,
// then publishes the exact pair and completion atomically. Its deadline is the
// controller operation context; committed pages survive any later timeout.
func (s *ClaimStore) FinalizeReport(ctx context.Context, claim auditstore.ControllerClaim, revision uint64) (bool, error) {
	changed := false
	for range 32 {
		advanced, done, err := s.finalizeReportStep(ctx, claim, revision)
		changed = changed || advanced
		if err != nil || done || !advanced {
			return changed, err
		}
	}
	return changed, nil
}

func (s *ClaimStore) finalizeReportStep(ctx context.Context, claim auditstore.ControllerClaim, revision uint64) (bool, bool, error) {
	if validateClaimIdentity(claim) != nil || revision == 0 {
		return false, false, auditstore.ErrInvalid
	}
	changed, done := false, false
	err := persistencepostgres.Within(ctx, s.db, pgx.TxOptions{}, func(outer pgx.Tx) error {
		changed, done = false, false
		tx, err := outer.Begin(ctx)
		if err != nil {
			return err
		}
		defer func() { _ = tx.Rollback(ctx) }()
		err = func() error {
			if err := auditClaims.Lock(ctx, tx, claim.AuditID, claim.HolderID, int64(claim.Epoch)); err != nil {
				if errors.Is(err, persistencepostgres.ErrControllerClaimLost) {
					return auditstore.ErrClaimLost
				}
				return err
			}
			var id string
			if err := tx.QueryRow(ctx, `SELECT audit_id FROM audits WHERE audit_id=$1 FOR UPDATE`, claim.AuditID).Scan(&id); err != nil {
				if errors.Is(err, pgx.ErrNoRows) {
					return auditstore.ErrClaimLost
				}
				return err
			}
			bound := NewClaimStore(tx, s.storage)
			audit, err := bound.getAuditTrusted(ctx, claim.AuditID)
			if err != nil {
				return err
			}
			if audit.State == auditstore.AuditCompleted {
				done = true
				return nil
			}
			if audit.State != auditstore.AuditFinalizing || audit.Revision != revision {
				return auditstore.ErrPrecondition
			}
			var ready bool
			if err := tx.QueryRow(ctx, reportReadySQL, audit.AuditID).Scan(&ready); err != nil {
				return err
			}
			if !ready {
				return auditstore.ErrPrecondition
			}
			// Reuse the existing NOWAIT Project/Finding fence and its lock order.
			// A Project deleter holding its parent lock never deadlocks on this Audit.
			if err := NewFindingEventsTx(tx, s.storage).LockFindingCorrelationFence(ctx, audit.ProjectID); err != nil {
				return err
			}
			var projectRevision uint64
			if err := tx.QueryRow(ctx, `SELECT revision FROM finding_correlation_fences WHERE project_id=$1`, audit.ProjectID).Scan(&projectRevision); err != nil {
				return err
			}
			var raw []byte
			if err := tx.QueryRow(ctx, `SELECT report_progress FROM audits WHERE audit_id=$1`, audit.AuditID).Scan(&raw); err != nil {
				return err
			}
			progress := reportProgress{AuditRevision: audit.Revision, ProjectRevision: projectRevision, Phase: "tasks"}
			if raw != nil {
				var saved reportProgress
				if strictjson.Decode(raw, &saved) != nil || !saved.valid(audit) {
					return errReportInvalid
				}
				if saved.AuditRevision == audit.Revision && saved.ProjectRevision == projectRevision {
					progress = saved
				} else {
					progress.Rebuilds = saved.Rebuilds + 1
					progress.TotalPages, progress.TotalBytes = saved.TotalPages, saved.TotalBytes
				}
			}
			if progress.Rebuilds > reportRebuilds || progress.TotalPages > reportPages || progress.TotalBytes > reportMachineBytes {
				return errReportBudget
			}
			service := artifacts.NewService(s.storage.Repository(tx))
			if progress.Phase == "publish" {
				err = bound.publishReport(ctx, claim, audit, progress, service)
				done = err == nil
			} else {
				err = bound.prepareReportPage(ctx, audit, &progress, service)
				if err == nil {
					encoded, encodeErr := json.Marshal(progress)
					if encodeErr != nil {
						return encodeErr
					}
					_, err = tx.Exec(ctx, `UPDATE audits SET report_progress=$2::jsonb WHERE audit_id=$1`, audit.AuditID, encoded)
				}
			}
			if err != nil {
				return err
			}
			live, err := bound.claimLive(ctx, claim)
			if err != nil {
				return err
			}
			if !live {
				return auditstore.ErrClaimLost
			}
			changed = true
			return nil
		}()
		if err != nil {
			return err
		}
		return tx.Commit(ctx)
	})
	if errors.Is(err, errReportBudget) || errors.Is(err, errReportInvalid) || errors.Is(err, errStoredTask) || errors.Is(err, errStoredProjectFinding) || errors.Is(err, blob.ErrIntegrity) || errors.Is(err, artifacts.ErrArtifactNotFound) || errors.Is(err, artifacts.ErrAuditArtifactCollision) {
		// Failure is a separate claim/revision CAS after the failed preparation
		// transaction rolled back. A concurrent cancellation/deletion wins normally.
		reason := &auditstore.StopReason{Code: "report-invalid", Message: "The aggregate report could not satisfy its input or size contract."}
		if errors.Is(err, errReportBudget) {
			reason = &auditstore.StopReason{Code: "report-budget-exhausted", Message: "The aggregate report exhausted its cumulative preparation budget while inputs changed."}
		}
		_, failErr := s.TransitionClaimed(ctx, auditstore.ClaimedTransitionParams{Claim: claim, ExpectedRevision: revision, ExpectedState: auditstore.AuditFinalizing, TargetState: auditstore.AuditFailed, Reason: reason})
		return failErr == nil, true, failErr
	}
	return changed && err == nil, done && err == nil, err
}

func (p reportProgress) valid(a auditstore.Audit) bool {
	return p.AuditRevision > 0 && p.ProjectRevision > 0 && (p.AfterID == "" || contracts.ValidResourceID(p.AfterID)) && p.AfterTask >= 0 && p.AfterTask <= a.Limits.MaxItemsTotal &&
		p.Pages >= 0 && p.Pages <= reportPages &&
		p.Bytes >= 0 && p.Bytes <= reportMachineBytes && p.Findings >= 0 && p.Findings <= reportFindings &&
		p.Rebuilds >= 0 && p.Rebuilds < contracts.MaxExactInteger &&
		p.TotalPages >= p.Pages && p.TotalPages <= contracts.MaxExactInteger && p.TotalBytes >= p.Bytes && p.TotalBytes <= contracts.MaxExactInteger &&
		(p.Phase == "tasks" || p.Phase == "executions" || p.Phase == "findings" || p.Phase == "publish")
}

func reportName(p reportProgress, suffix string) string {
	return fmt.Sprintf("report-a%d-p%d-%s", p.AuditRevision, p.ProjectRevision, suffix)
}
