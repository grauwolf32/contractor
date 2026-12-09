package auditservice

import (
	"context"
	"encoding/json"
	"errors"
	"slices"

	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/ownerstore"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

type DuplicateFindingSelection struct {
	FindingID string `json:"findingId" strictjson:"required"`
	Revision  uint64 `json:"revision" strictjson:"required"`
}

type DuplicateReviewResult struct {
	ProjectRevision uint64                             `json:"projectRevision"`
	SelectedCount   int                                `json:"selectedCount"`
	Groups          []auditdomain.DuplicateReviewGroup `json:"groups"`
}

func validDuplicateSelection(selection []DuplicateFindingSelection) bool {
	if len(selection) < 2 || len(selection) > auditdomain.MaximumDuplicateReviewFindings {
		return false
	}
	seen := map[string]bool{}
	for _, item := range selection {
		if !contracts.ValidResourceID(item.FindingID) || item.Revision < 1 || item.Revision > contracts.MaxExactInteger || seen[item.FindingID] {
			return false
		}
		seen[item.FindingID] = true
	}
	return true
}

func (s *Service) ReviewFindingDuplicates(ctx context.Context, owner, project string, selection []DuplicateFindingSelection) (DuplicateReviewResult, error) {
	result := DuplicateReviewResult{}
	if !validDuplicateSelection(selection) {
		return result, auditstore.ErrInvalid
	}
	before, err := s.reads().CorrelationFence(ctx, owner, project, nil)
	if err != nil {
		return result, err
	}
	inputs := make([]auditdomain.DuplicateReviewInput, len(selection))
	for i, item := range selection {
		inputs[i].FindingID = item.FindingID
		inputs[i].Revision = item.Revision
	}
	inputs, readErr := s.reads().DuplicateReviewInputs(ctx, owner, project, inputs)
	if err = s.reads().CheckCorrelationFence(ctx, owner, before); err != nil {
		return result, err
	}
	if readErr != nil {
		return result, readErr
	}
	result.ProjectRevision = before.ProjectRevision
	result.SelectedCount = len(inputs)
	result.Groups = auditdomain.ReviewDuplicateFindings(inputs)
	// Bound both transferred JSON and repeated pair explanations before returning.
	raw, err := json.Marshal(result)
	if err == nil && len(raw) > 256<<10 {
		return DuplicateReviewResult{}, auditstore.ErrCorrelationItemTooLarge
	}
	return result, err
}

type ConfirmFindingDuplicatesParams struct {
	OwnerID        string                      `json:"-"`
	ProjectID      string                      `json:"-"`
	Target         DuplicateFindingSelection   `json:"target" strictjson:"required"`
	Members        []DuplicateFindingSelection `json:"members" strictjson:"required"`
	Rationale      string                      `json:"rationale" strictjson:"required"`
	IdempotencyKey string                      `json:"-"`
}

type ConfirmFindingDuplicatesResult struct {
	Target   DuplicateFindingSelection   `json:"target" strictjson:"required"`
	Members  []DuplicateFindingSelection `json:"members" strictjson:"required"`
	Replayed bool                        `json:"replayed" strictjson:"required"`
}

// ConfirmFindingDuplicates uses one existing keyed receipt and one transaction
// around ordinary assessments. A stale final member rolls back all earlier edits.
func (s *Service) ConfirmFindingDuplicates(ctx context.Context, p ConfirmFindingDuplicatesParams) (ConfirmFindingDuplicatesResult, error) {
	var result ConfirmFindingDuplicatesResult
	selection := append(slices.Clone(p.Members), p.Target)
	if !validDuplicateSelection(selection) || !validRationale(p.Rationale) || !contracts.ValidIdempotencyKey(p.IdempotencyKey) {
		return result, auditstore.ErrInvalid
	}
	digest, err := contentdigest.CanonicalJSON(p)
	if err != nil {
		return result, err
	}
	err = persistencepostgres.InTxWithRetry(ctx, s.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		// The endpoint addresses the Project. The target is request content, so
		// changing it with the same key must conflict with the original receipt.
		key := persistencepostgres.ProjectReceiptKey(p.OwnerID, p.ProjectID, p.ProjectID, "finding.duplicates", p.IdempotencyKey)
		receipt, replayed, err := persistencepostgres.KeyedMutation(ctx, tx, key, digest, func() (persistencepostgres.Receipt, error) {
			// Share the ordinary assessment lock domain before checking target revision.
			// Assessments take the same fence before modifying duplicate edges.
			if err := ownerstore.NewTx(tx, s.storage).LockDuplicateReview(ctx, p.OwnerID, p.ProjectID); err != nil {
				return persistencepostgres.Receipt{}, err
			}
			target, err := querystore.New(tx, s.storage).GetProjectFinding(ctx, p.OwnerID, p.ProjectID, p.Target.FindingID)
			if err != nil {
				return persistencepostgres.Receipt{}, err
			}
			if target.Revision != p.Target.Revision {
				return persistencepostgres.Receipt{}, auditstore.ErrPrecondition
			}
			if target.DuplicateTargetID != nil {
				return persistencepostgres.Receipt{}, auditstore.ErrInvalid
			}
			saved := ConfirmFindingDuplicatesResult{Target: p.Target, Members: []DuplicateFindingSelection{}}
			for _, member := range p.Members {
				current, err := querystore.New(tx, s.storage).GetProjectFinding(ctx, p.OwnerID, p.ProjectID, member.FindingID)
				if err != nil {
					return persistencepostgres.Receipt{}, err
				}
				if current.Revision != member.Revision {
					return persistencepostgres.Receipt{}, auditstore.ErrPrecondition
				}
				finding, err := ownerstore.NewTx(tx, s.storage).AssessProjectFinding(ctx, auditstore.ProjectFindingEdit{OwnerID: p.OwnerID, ProjectID: p.ProjectID, FindingID: member.FindingID, ExpectedRevision: member.Revision, Verdict: auditstore.VerdictDuplicate, Rationale: p.Rationale, DuplicateTargetID: &p.Target.FindingID})
				if err != nil {
					return persistencepostgres.Receipt{}, err
				}
				saved.Members = append(saved.Members, DuplicateFindingSelection{FindingID: finding.FindingID, Revision: finding.Revision})
			}
			raw, err := json.Marshal(saved)
			return persistencepostgres.Receipt{Operation: "finding.duplicates", ResourceID: p.Target.FindingID, OwnerID: p.OwnerID, ProjectID: p.ProjectID, Response: raw}, err
		})
		if errors.Is(err, persistencepostgres.ErrReceiptMismatch) {
			return contracts.ErrIdempotencyConflict
		}
		if err != nil {
			return err
		}
		if receipt.Operation != "finding.duplicates" || receipt.OwnerID != p.OwnerID || receipt.ProjectID != p.ProjectID || receipt.ResourceID != p.Target.FindingID || strictjson.Decode(receipt.Response, &result) != nil || !validDuplicateSelection(append(slices.Clone(result.Members), result.Target)) || result.Target != p.Target || len(result.Members) != len(p.Members) {
			return errors.New("invalid duplicate-group receipt")
		}
		for i, member := range result.Members {
			if member.FindingID != p.Members[i].FindingID || member.Revision != p.Members[i].Revision+1 {
				return errors.New("duplicate-group receipt disagrees with selection")
			}
		}
		result.Replayed = replayed
		return nil
	})
	return result, err
}
