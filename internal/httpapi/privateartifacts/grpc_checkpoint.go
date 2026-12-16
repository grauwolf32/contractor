package privateartifacts

import (
	"context"
	"errors"
	"time"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/httpapi/artifacttransfer"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimewire"
	"google.golang.org/grpc"
)

func assignment(g controlplane.AllocationGrant) runstore.CheckpointAssignment {
	return runstore.CheckpointAssignment{Run: g.RunID, Stage: g.StageExecutionID, Allocation: g.AllocationID, Agent: g.LogicalAgentName, Namespace: g.Namespace}
}

func checkpointError(err error) error {
	switch {
	case errors.Is(err, runstore.ErrInputCapacity), errors.Is(err, runstore.ErrInvalid), errors.Is(err, runstore.ErrConflict), errors.Is(err, runstore.ErrInputUnavailable):
		return errInvalidRequest
	}
	return err
}

func canWriteCheckpoint(g controlplane.AllocationGrant) bool {
	if !g.Lost && g.Checkpoint != nil && g.Checkpoint.Mode == contracts.CaptureContext {
		return g.AskHuman == nil && g.Checkpoint.Artifact.Equal(contracts.CheckpointBinding(g.RunID, g.StageExecutionID))
	}
	if g.Lost || g.AskHuman == nil {
		return false
	}
	if g.Checkpoint == nil {
		return g.AskHuman.SourceStageExecutionID == g.StageExecutionID
	}
	return g.Checkpoint.Mode == contracts.ResumeAndAsk && g.AskHuman.SourceStageExecutionID != g.StageExecutionID
}

func (h *allocationRPCServer) checkCheckpointWriter(ctx context.Context, scope allocationRPCContext, input payloadWriteHeader) error {
	g := scope.grant
	binding := contracts.CheckpointBinding(g.RunID, g.StageExecutionID)
	if *input.Purpose != "checkpoint" || input.MediaType != runstore.CheckpointMediaType || input.CreateOnly == nil || *input.Size > runstore.MaxCheckpointBytes ||
		input.Artifact.Namespace != binding.Namespace || input.Artifact.Name == "" {
		return errInvalidRequest
	}
	if !canWriteCheckpoint(g) || h.owner.dependencies.Checkpoints == nil {
		return errArtifactAccessDenied
	}
	bounded, cancel := artifacttransfer.StorageContext(ctx)
	defer cancel()
	a := assignment(g)
	a.BindingName = input.Artifact.Name
	return checkpointError(h.owner.dependencies.Checkpoints.CheckCheckpointWriter(bounded, a))
}

func (h *allocationRPCServer) writeCheckpoint(ctx context.Context, scope allocationRPCContext, name string, data []byte) (artifacts.WriteResult, error) {
	var result artifacts.WriteResult
	err := h.withGrant(ctx, func(ctx context.Context, g controlplane.AllocationGrant) error {
		if _, err := h.owner.runStoreForGrant(scope.grant.AllocationID, g, scope.identity, true); err != nil {
			return err
		}
		if !canWriteCheckpoint(g) || assignment(g) != assignment(scope.grant) {
			return errArtifactAccessDenied
		}
		var err error
		a := assignment(g)
		a.BindingName = name
		a.PlannerTimeout = h.owner.dependencies.PlannerTimeout
		result, err = h.owner.dependencies.Checkpoints.WriteWorkerCheckpoint(ctx, a, data)
		return checkpointError(err)
	})
	return result, err
}

func (h *allocationRPCServer) readCheckpoint(ctx context.Context, scope allocationRPCContext, request *pb.ArtifactReadTarget, stream grpc.ServerStreamingServer[pb.ArtifactReadFrame]) error {
	var input artifactTargetRPC
	if runtimewire.DecodeDomain(request, &input, runtimewire.BulkHeaderBytes, runtimewire.BulkHeaderBytes+rpcEnvelopeBytes) != nil || input.Scope != nil || input.Artifact.ValidateExact() != nil {
		return allocationDomainError(ctx, errInvalidRequest)
	}
	if _, loaded := h.checkpoints.LoadOrStore(scope.grant.AllocationID, true); loaded {
		return allocationDomainError(ctx, errInvalidRequest)
	}
	defer h.checkpoints.Delete(scope.grant.AllocationID)
	var result artifacts.ReadResult
	err := h.withGrant(ctx, func(ctx context.Context, g controlplane.AllocationGrant) error {
		if _, err := h.owner.runStoreForGrant(scope.grant.AllocationID, g, scope.identity, true); err != nil {
			return err
		}
		if g.Lost || (g.Checkpoint == nil || !g.Checkpoint.Artifact.SameExact(input.Artifact)) && !(g.AskHuman != nil && canWriteCheckpoint(g)) || h.owner.dependencies.Checkpoints == nil {
			return errArtifactAccessDenied
		}
		var err error
		result, err = h.owner.dependencies.Checkpoints.ReadWorkerCheckpoint(ctx, assignment(g), input.Artifact)
		return checkpointError(err)
	})
	if err != nil {
		return allocationDomainError(ctx, err)
	}
	_ = scope.controller.SetWriteDeadline(time.Now().Add(artifacttransfer.Duration(int64(len(result.Payload.Data)))))
	return sendArtifactPayload(stream, result)
}
