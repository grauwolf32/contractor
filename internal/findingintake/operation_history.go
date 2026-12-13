package findingintake

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"strings"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	operationMediaType       = "application/vnd.contractor.operation+json"
	maxOperationBytes        = 256 << 10
	maxOperationHistoryBytes = 4 << 20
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

type operationHistory struct {
	Schema     string                    `json:"schema"`
	Kind       string                    `json:"kind"`
	ReceiptID  string                    `json:"receiptId"`
	RunID      string                    `json:"runId"`
	Operations []contracts.ExactArtifact `json:"operations"`
}

// Receipt history links exact shared Project versions. These are provenance,
// outside the primary material set used for informational correlation.
func retainOperationHistory(ctx context.Context, service *artifacts.Service, run artifacts.ScopedStore, grant controlplane.AllocationGrant, projectID, receiptID string, input Submission) error {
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
	for _, meta := range metadata {
		if meta == nil {
			return ErrAccessDenied
		}
		total += meta.Size
		if meta.MediaType != operationMediaType || meta.Size <= 0 || meta.Size > maxOperationBytes || total > maxOperationHistoryBytes ||
			meta.Ref.Name != operationName(grant.AllocationID, input.InvocationID, meta.Digest) {
			return ErrInvalid
		}
	}
	history := operationHistory{Schema: auditdomain.FindingSourceHistorySchema, Kind: "operations", ReceiptID: receiptID, RunID: grant.RunID}
	for _, meta := range metadata {
		name := deterministicID("operation", grant.RunID, meta.Ref.Namespace, meta.Ref.Name, *meta.Ref.Revision)
		retained, err := retainFindingArtifact(ctx, service, grant.RunID, projectID, artifactpolicy.FindingMaterialsNamespace, name, meta.Exact())
		if err != nil {
			return err
		}
		history.Operations = append(history.Operations, retained)
	}
	data, err := strictjson.Canonical(history)
	if err != nil {
		return err
	}
	project, err := artifacts.ProjectScope(projectID)
	if err != nil {
		return err
	}
	target := contracts.ArtifactRef{Namespace: artifactpolicy.FindingHistoryNamespace, Name: auditdomain.FindingSourceHistoryName(receiptID, history.Kind, grant.RunID)}
	_, err = service.CreateFrozen(ctx, project, target, artifacts.Payload{MediaType: "application/json", Data: data})
	return err
}
