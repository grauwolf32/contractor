package planner

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/contracts"
)

type RunArtifactMetadataReader interface {
	Metadata(context.Context, contracts.ArtifactRef) (artifacts.Metadata, error)
}

// ArtifactServiceInspector resolves the RunScope supplied by each invocation
// and is suitable for a process-wide PlannerFactory registry.
type ArtifactServiceInspector struct {
	service *artifacts.Service
}

func NewArtifactServiceInspector(service *artifacts.Service) (*ArtifactServiceInspector, error) {
	if service == nil {
		return nil, fmt.Errorf("ArtifactStore service is required")
	}
	return &ArtifactServiceInspector{service: service}, nil
}

func (i *ArtifactServiceInspector) Inspect(
	ctx context.Context, runID string, ref contracts.ArtifactRef,
) (ArtifactMetadata, error) {
	store, err := i.service.Run(runID)
	if err != nil {
		return ArtifactMetadata{}, err
	}
	result, err := inspectExact(ctx, store, ref)
	if err != nil {
		return ArtifactMetadata{}, err
	}
	return ArtifactMetadata{MediaType: result.MediaType}, nil
}

// inspectExact reads the metadata of the exact revision ref names. Its errors
// keep the classification of artifacts.IsExactReferenceRejection: a malformed
// ref is a contracts validation error, and metadata that describes another
// revision is ErrArtifactIntegrity, which no repeated read repairs.
func inspectExact(
	ctx context.Context, store RunArtifactMetadataReader, ref contracts.ArtifactRef,
) (artifacts.Metadata, error) {
	if err := ref.ValidateExact(); err != nil {
		return artifacts.Metadata{}, err
	}
	result, err := store.Metadata(ctx, ref.Clone())
	if err != nil {
		return artifacts.Metadata{}, err
	}
	if !result.Ref.SameExact(ref) {
		return artifacts.Metadata{}, fmt.Errorf(
			"%w: ArtifactStore resolved a different artifact revision", blob.ErrIntegrity,
		)
	}
	return result, nil
}

// VerifyWorkerArtifacts checks Worker inputs and outputs in name order.
// Their callers classify the same exact-reference errors differently (PLN-R118).
func VerifyWorkerArtifacts(ctx context.Context, runID string, inspector ArtifactInspector, refs map[string]contracts.ArtifactRef) error {
	for names := range slices.Chunk(slices.Sorted(maps.Keys(refs)), artifacts.MaxExactReadBatchSize) {
		batch := make([]contracts.ArtifactRef, len(names))
		for i, name := range names {
			batch[i] = refs[name]
		}
		var failure error
		inspectArtifactBatch(ctx, runID, inspector, batch, func(_ int, _ ArtifactMetadata, err error) bool {
			failure = err
			return err == nil
		})
		if failure != nil {
			return failure
		}
	}
	return nil
}

// inspectArtifactBatch stops at the first rejection, including a candidate's
// media type mismatch. In-memory inspectors already have individual descriptors.
func inspectArtifactBatch(ctx context.Context, runID string, inspector ArtifactInspector, refs []contracts.ArtifactRef, accept func(int, ArtifactMetadata, error) bool) {
	var batchErr error
	if service, ok := inspector.(*ArtifactServiceInspector); ok && len(refs) > 1 {
		values, err := service.inspectBatch(ctx, runID, refs)
		if err == nil {
			for i, ref := range refs {
				metadata, cause := exactResultMetadata(ref, values[i])
				if !accept(i, metadata, cause) {
					return
				}
			}
			return
		}
		if ctx.Err() != nil {
			accept(0, ArtifactMetadata{}, ctx.Err())
			return
		}
		// A batch error has no ordinal. Diagnose this chunk in order, preserving
		// an earlier rejection even if a later read failed transiently.
		batchErr = err
	}
	for i, ref := range refs {
		if err := ref.ValidateExact(); err != nil {
			accept(i, ArtifactMetadata{}, err)
			return
		}
		metadata, err := inspector.Inspect(ctx, runID, ref.Clone())
		if !accept(i, metadata, err) {
			return
		}
	}
	// Successful diagnostic reads cannot turn a failed batch into acceptance.
	if batchErr != nil {
		accept(0, ArtifactMetadata{}, batchErr)
	}
}

func (i *ArtifactServiceInspector) inspectBatch(ctx context.Context, runID string, refs []contracts.ArtifactRef) ([]contracts.ExactArtifact, error) {
	store, err := i.service.Run(runID)
	if err != nil {
		return nil, err
	}
	detached := make([]contracts.ArtifactRef, len(refs))
	for index, ref := range refs {
		if err := ref.ValidateExact(); err != nil {
			return nil, err
		}
		detached[index] = ref.Clone()
	}
	return store.ResolveBindings(ctx, detached)
}

func exactResultMetadata(ref contracts.ArtifactRef, value contracts.ExactArtifact) (ArtifactMetadata, error) {
	if value == (contracts.ExactArtifact{}) {
		return ArtifactMetadata{}, artifacts.ErrArtifactNotFound
	}
	if !value.Ref.SameExact(ref) {
		return ArtifactMetadata{}, blob.ErrIntegrity
	}
	return ArtifactMetadata{MediaType: value.MediaType}, nil
}
