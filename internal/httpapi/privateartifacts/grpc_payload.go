package privateartifacts

import (
	"context"
	"errors"
	"io"
	"strings"
	"sync"
	"time"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/httpapi/artifacttransfer"
	"github.com/grauwolf32/contractor/internal/runtimewire"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type payloadMetadata struct {
	APIVersion        string                `json:"apiVersion"`
	Artifact          contracts.ArtifactRef `json:"artifact"`
	MediaType         string                `json:"mediaType"`
	Size              int64                 `json:"size"`
	BindingCreatedAt  string                `json:"bindingCreatedAt"`
	RevisionCreatedAt string                `json:"revisionCreatedAt"`
}

func payloadRPCMetadata(ctx context.Context, ref contracts.ArtifactRef, mediaType string, size int64, binding, revision time.Time) (*pb.ArtifactPayloadMetadata, error) {
	if (contracts.ArtifactReadResult{APIVersion: contracts.APIVersion, Artifact: ref, MediaType: mediaType, Size: size}).Validate() != nil || size > artifacts.MaxPayloadSize {
		return nil, runtimewire.Error(ctx, codes.Internal, "invalid_response", false)
	}
	return encodeAllocationResponse(ctx, payloadMetadata{contracts.APIVersion, ref, mediaType, size, binding.UTC().Format(time.RFC3339Nano), revision.UTC().Format(time.RFC3339Nano)}, new(pb.ArtifactPayloadMetadata), runtimewire.BulkHeaderBytes)
}

func (scope allocationRPCContext) beginPayload(size int64) {
	deadline := time.Now().Add(artifacttransfer.Duration(size))
	_ = scope.controller.SetReadDeadline(deadline)
	_ = scope.controller.SetWriteDeadline(deadline)
}
func (scope allocationRPCContext) beginStorage() {
	_ = scope.controller.SetReadDeadline(time.Time{})
	_ = scope.controller.SetWriteDeadline(time.Time{})
}
func (scope allocationRPCContext) beforeReceipt() {
	scope.releaseTransfer()
	_ = scope.controller.SetWriteDeadline(time.Now().Add(artifacttransfer.Duration(0)))
}

func bulkReceiveError(ctx context.Context, err error) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if errors.Is(err, io.EOF) || status.Code(err) == codes.ResourceExhausted {
		return errInvalidRequest
	}
	return err
}

func isBulkRPC(method string) bool {
	switch method {
	case pb.Artifact_Read_FullMethodName, pb.Artifact_ReadPrefixBatch_FullMethodName,
		pb.Artifact_Write_FullMethodName, pb.Artifact_SubmitFinding_FullMethodName:
		return true
	}
	return false
}

func (h *allocationRPCServer) Read(request *pb.ArtifactReadTarget, stream grpc.ServerStreamingServer[pb.ArtifactReadFrame]) error {
	ctx := stream.Context()
	scope := ctx.Value(allocationRPCContextKey{}).(allocationRPCContext)
	scope.beginStorage()
	if request.GetOperation() == "checkpoint" {
		defer scope.beforeReceipt()
		return h.readCheckpoint(ctx, scope, request, stream)
	}
	err := h.withReadTarget(ctx, request, false, func(ctx context.Context, store artifacts.ScopedStore, ref contracts.ArtifactRef) error {
		bounded, cancel := artifacttransfer.StorageContext(ctx)
		result, err := store.Read(bounded, ref)
		cancel()
		if err != nil {
			return err
		}
		_ = scope.controller.SetWriteDeadline(time.Now().Add(artifacttransfer.Duration(int64(len(result.Payload.Data)))))
		return sendArtifactPayload(stream, result)
	})
	scope.beforeReceipt()
	if err != nil {
		return allocationDomainError(ctx, err)
	}
	return nil
}

func sendArtifactPayload(stream grpc.ServerStreamingServer[pb.ArtifactReadFrame], result artifacts.ReadResult) error {
	metadata, err := payloadRPCMetadata(stream.Context(), result.Ref, result.Payload.MediaType, int64(len(result.Payload.Data)), result.BindingCreatedAt, result.RevisionCreatedAt)
	if err != nil {
		return err
	}
	if err := stream.Send(&pb.ArtifactReadFrame{Frame: &pb.ArtifactReadFrame_Header{Header: metadata}}); err != nil {
		return err
	}
	for offset := 0; offset < len(result.Payload.Data); {
		length := runtimewire.BulkChunkSize(len(result.Payload.Data) - offset)
		if err := stream.Send(&pb.ArtifactReadFrame{Frame: &pb.ArtifactReadFrame_Chunk{Chunk: result.Payload.Data[offset : offset+length]}}); err != nil {
			return err
		}
		offset += length
	}
	return nil
}

// ReadPrefixBatch holds the ordinary Run read authority and one transfer
// permit through the last send. The count makes a short stream detectable.
func (h *allocationRPCServer) ReadPrefixBatch(request *pb.ArtifactListRequest, stream grpc.ServerStreamingServer[pb.ArtifactReadFrame]) error {
	ctx := stream.Context()
	scope := ctx.Value(allocationRPCContextKey{}).(allocationRPCContext)
	var input artifactListRPC
	if runtimewire.DecodeDomain(request, &input, runtimewire.BulkHeaderBytes, runtimewire.BulkHeaderBytes+rpcEnvelopeBytes) != nil ||
		input.Namespace == nil || input.NamePrefix == nil || input.Cursor != nil {
		return allocationDomainError(ctx, errInvalidRequest)
	}
	if scope.grant.Checkpoint.IsBranch() {
		return allocationDomainError(ctx, errArtifactAccessDenied)
	}
	store, err := h.owner.runStoreForGrant(scope.grant.AllocationID, scope.grant, scope.identity, false)
	if err != nil {
		return allocationDomainError(ctx, err)
	}
	scope.beginStorage()
	defer scope.beforeReceipt()
	bounded, cancel := artifacttransfer.StorageContext(ctx)
	results, err := store.ReadPrefixBatch(bounded, *input.Namespace, *input.NamePrefix, input.Limit)
	cancel()
	if err != nil {
		return allocationDomainError(ctx, err)
	}
	if len(results) > input.Limit {
		return runtimewire.Error(ctx, codes.Internal, "invalid_response", false)
	}
	var size int64
	var previous string
	for _, result := range results {
		size += int64(len(result.Payload.Data))
		if size > artifacts.MaxPayloadSize || result.Ref.Namespace != *input.Namespace ||
			!strings.HasPrefix(result.Ref.Name, *input.NamePrefix) || result.Ref.Name <= previous {
			return runtimewire.Error(ctx, codes.Internal, "invalid_response", false)
		}
		previous = result.Ref.Name
	}
	_ = scope.controller.SetWriteDeadline(time.Now().Add(artifacttransfer.Duration(size)))
	if err := stream.Send(&pb.ArtifactReadFrame{Frame: &pb.ArtifactReadFrame_BatchCount{BatchCount: uint32(len(results))}}); err != nil {
		return err
	}
	for _, result := range results {
		if err := sendArtifactPayload(stream, result); err != nil {
			return err
		}
	}
	return nil
}

type payloadWriteHeader struct {
	Purpose          *string               `json:"purpose,omitempty"`
	Artifact         contracts.ArtifactRef `json:"artifact" strictjson:"required"`
	MediaType        string                `json:"mediaType" strictjson:"required"`
	Size             *uint64               `json:"size" strictjson:"required"`
	CreateOnly       *bool                 `json:"createOnly,omitempty"`
	ExpectedRevision *string               `json:"expectedRevision,omitempty"`
}

func (h *allocationRPCServer) Write(stream grpc.ClientStreamingServer[pb.ArtifactWriteFrame, pb.ArtifactPayloadMetadata]) error {
	ctx := stream.Context()
	scope := ctx.Value(allocationRPCContextKey{}).(allocationRPCContext)
	finish := sync.OnceFunc(scope.beforeReceipt)
	defer finish()
	first, err := stream.Recv()
	if err != nil {
		return allocationDomainError(ctx, bulkReceiveError(ctx, err))
	}
	var input payloadWriteHeader
	if len(first.ProtoReflect().GetUnknown()) != 0 || first.GetHeader() == nil || runtimewire.DecodeDomain(first.GetHeader(), &input, runtimewire.BulkHeaderBytes, runtimewire.BulkFrameBytes) != nil || input.Size == nil || input.Artifact.Validate() != nil || input.Artifact.Revision != nil || !contracts.ValidMediaType(input.MediaType) || (input.CreateOnly == nil) == (input.ExpectedRevision == nil) || input.CreateOnly != nil && !*input.CreateOnly || input.ExpectedRevision != nil && contracts.ValidateOpaqueID("expected revision", *input.ExpectedRevision) != nil {
		return allocationDomainError(ctx, errInvalidRequest)
	}
	if *input.Size > artifacts.MaxPayloadSize {
		return allocationDomainError(ctx, blob.ErrTooLarge)
	}
	if _, err := h.owner.runStoreForGrant(scope.grant.AllocationID, scope.grant, scope.identity, true); err != nil {
		return allocationDomainError(ctx, err)
	}
	if input.Purpose != nil {
		if err := h.checkCheckpointWriter(ctx, scope, input); err != nil {
			return allocationDomainError(ctx, err)
		}
		if _, loaded := h.checkpoints.LoadOrStore(scope.grant.AllocationID, true); loaded {
			return allocationDomainError(ctx, errInvalidRequest)
		}
		defer h.checkpoints.Delete(scope.grant.AllocationID)
	} else if input.Artifact.Namespace == artifactpolicy.CheckpointNamespace {
		return allocationDomainError(ctx, errArtifactAccessDenied)
	}
	scope.beginPayload(int64(*input.Size))
	payload := make([]byte, int(*input.Size))
	for offset := 0; offset < len(payload); {
		frame, err := stream.Recv()
		if err != nil {
			return allocationDomainError(ctx, bulkReceiveError(ctx, err))
		}
		length := runtimewire.BulkChunkSize(len(payload) - offset)
		if len(frame.ProtoReflect().GetUnknown()) != 0 || frame.GetHeader() != nil || len(frame.GetChunk()) != length {
			return allocationDomainError(ctx, errInvalidRequest)
		}
		copy(payload[offset:offset+length], frame.GetChunk())
		offset += length
	}
	if _, err := stream.Recv(); !errors.Is(err, io.EOF) {
		if err == nil {
			err = errInvalidRequest
		} else {
			err = bulkReceiveError(ctx, err)
		}
		return allocationDomainError(ctx, err)
	}
	scope.beginStorage()
	bounded, cancel := artifacttransfer.StorageContext(ctx)
	defer cancel()
	var result artifacts.WriteResult
	if input.Purpose != nil {
		result, err = h.writeCheckpoint(bounded, scope, input.Artifact.Name, payload)
	} else {
		result, err = h.owner.writeArtifactPayload(bounded, scope.grant.AllocationID, scope.identity, input.Artifact, input.MediaType, payload, input.ExpectedRevision)
	}
	finish()
	if err != nil {
		return allocationDomainError(ctx, err)
	}
	metadata, err := payloadRPCMetadata(ctx, result.Ref, result.MediaType, result.Size, result.BindingCreatedAt, result.RevisionCreatedAt)
	if err != nil {
		return err
	}
	return stream.SendAndClose(metadata)
}
