package findingintake

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"strings"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/jackc/pgx/v5"
)

const (
	operationMediaType       = findinghistory.OperationMediaType
	maxOperationBytes        = findinghistory.MaxOperationBytes
	maxOperationHistoryBytes = findinghistory.MaxOperationHistoryBytes
)

// ValidateOperationRefs checks the optional history list at both frame and intake boundaries.
// The authenticated Worker namespace and immutable bytes are checked inside the transaction.
func ValidateOperationRefs(refs []contracts.ArtifactRef) error {
	if refs == nil {
		return nil
	}
	if len(refs) == 0 || len(refs) > MaxEvidenceRefs {
		return ErrInvalid
	}
	seen := make(map[string]bool, len(refs))
	for _, ref := range refs {
		suffix, ok := strings.CutPrefix(ref.Name, "operation-")
		if ref.ValidateExact() != nil || !ok || len(suffix) != 64 || strings.ToLower(suffix) != suffix || seen[ref.Name] {
			return ErrInvalid
		}
		if _, err := hex.DecodeString(suffix); err != nil {
			return ErrInvalid
		}
		seen[ref.Name] = true
	}
	return nil
}

func operationName(allocationID, invocationID, digest string) string {
	key := sha256.Sum256([]byte(allocationID + "\x00" + invocationID + "\x00" + digest))
	return "operation-" + hex.EncodeToString(key[:])
}

// Receipt history links exact shared Project versions. These are provenance,
// outside the primary material set used for informational correlation.
func retainOperationHistory(ctx context.Context, tx pgx.Tx, service *artifacts.Service, run artifacts.ScopedStore, grant controlplane.AllocationGrant, projectID, receiptID string, input Submission) error {
	for _, ref := range input.OperationRefs {
		if ref.Namespace != grant.Namespace {
			return ErrAccessDenied
		}
	}
	metadata, err := run.ExactMetadata(ctx, input.OperationRefs)
	if err != nil {
		return err
	}
	var total int64
	selected := make([]ExactArtifact, 0, len(metadata))
	for _, meta := range metadata {
		if meta == nil {
			return ErrAccessDenied
		}
		total += meta.Size
		if meta.MediaType != operationMediaType || meta.Size <= 0 || meta.Size > maxOperationBytes || total > maxOperationHistoryBytes ||
			meta.Ref.Name != operationName(grant.AllocationID, input.InvocationID, meta.Digest) {
			return ErrInvalid
		}
		selected = append(selected, meta.Exact())
	}
	retained, err := retainProjectObservations(ctx, service, grant.RunID, projectID, selected)
	if err != nil {
		return err
	}
	return findinghistory.Append(ctx, tx, projectID, findinghistory.Record{Kind: "operations", ReceiptID: receiptID, RunID: grant.RunID, Operations: retained}, nil)
}
