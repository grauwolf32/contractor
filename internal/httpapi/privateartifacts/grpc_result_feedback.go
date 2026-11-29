package privateartifacts

import (
	"context"
	"time"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runtimewire"
	"github.com/grauwolf32/contractor/internal/stageresult"
	"google.golang.org/grpc/codes"
)

// The batch descriptor is indexed by its exact binding and revision. An
// eligible result is advisory; final checks read the real store again.
type feedbackDescriptors map[[3]string]planner.ArtifactMetadata

func (d feedbackDescriptors) Inspect(_ context.Context, _ string, ref contracts.ArtifactRef) (planner.ArtifactMetadata, error) {
	value, ok := d[[3]string{ref.Namespace, ref.Name, *ref.Revision}]
	if !ok {
		return planner.ArtifactMetadata{}, artifacts.ErrArtifactNotFound
	}
	return value, nil
}

func (h *allocationRPCServer) CheckResultArtifacts(ctx context.Context, request *pb.ResultArtifactCheck) (*pb.ResultArtifactFeedback, error) {
	scope := ctx.Value(allocationRPCContextKey{}).(allocationRPCContext)
	grant := scope.grant
	if grant.ResultFeedback == nil {
		return nil, runtimewire.Error(ctx, codes.PermissionDenied, "artifact_access_denied", false)
	}
	checkGrant := func() error {
		current, err := h.owner.dependencies.Registry.GetGrant(grant.AllocationID)
		if err != nil || current.Lost || current.WriteFenced || current.RuntimeAgentID != scope.identity.principalID || current.RuntimeInstanceID != scope.identity.instanceID || current.StageExecutionID != grant.StageExecutionID || current.ResultFeedback == nil {
			return runtimewire.Error(ctx, codes.FailedPrecondition, "allocation_unavailable", false)
		}
		return nil
	}
	if err := checkGrant(); err != nil {
		return nil, err
	}
	store, err := h.owner.runStoreForGrant(grant.AllocationID, grant, scope.identity, false)
	if err != nil {
		return nil, allocationDomainError(ctx, err)
	}

	var input contracts.ResultArtifactCheck
	const requestLimit = contracts.MaxResultArtifactCheckBytes
	if runtimewire.DecodeDomain(request, &input, requestLimit, requestLimit+rpcEnvelopeBytes) != nil || input.Validate() != nil {
		return nil, allocationDomainError(ctx, errInvalidRequest)
	}
	slots := grant.ResultFeedback.Slots()
	result := stageresult.StageContentResult{APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "Result artifact check", Artifacts: map[string]contracts.ArtifactRef{}}
	refs := make([]contracts.ArtifactRef, 0, len(input.Artifacts))
	for _, item := range input.Artifacts {
		slot, ok := slots[item.Slot]
		if !ok || slot.From == nil || item.Artifact.Namespace != grant.Namespace || item.Artifact.Namespace != slot.From.Namespace || item.Artifact.Name != slot.From.Name {
			return nil, allocationDomainError(ctx, errArtifactAccessDenied)
		}
		result.Artifacts[item.Slot] = item.Artifact
		refs = append(refs, item.Artifact)
	}
	read, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	described, err := store.DescribeExact(read, refs)
	if grantErr := checkGrant(); grantErr != nil {
		return nil, grantErr
	}
	if err != nil {
		return nil, allocationDomainError(ctx, err)
	}
	if len(described) != len(refs) {
		return nil, allocationDomainError(ctx, blob.ErrIntegrity)
	}
	metadata := make(feedbackDescriptors, len(described))
	for i, item := range described {
		if !refs[i].SameExact(item.Ref) {
			return nil, allocationDomainError(ctx, blob.ErrIntegrity)
		}
		metadata[[3]string{item.Ref.Namespace, item.Ref.Name, *item.Ref.Revision}] = planner.ArtifactMetadata{MediaType: item.MediaType}
	}
	decision := contracts.ResultArtifactFeedback{Kind: "eligible"}
	if rejection := planner.ValidateCandidate(ctx, grant.RunID, slots, result, metadata); rejection != nil {
		if rejection.Feedback == nil {
			return nil, allocationDomainError(ctx, errInvalidRequest)
		}
		decision = *rejection.Feedback
	}
	if decision.Validate() != nil {
		return nil, runtimewire.Error(ctx, codes.Internal, "invalid_response", false)
	}
	return encodeAllocationResponse(ctx, decision, new(pb.ResultArtifactFeedback), contracts.MaxResultArtifactFeedbackBytes)
}
