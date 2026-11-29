//go:build integration

package privateartifacts

import (
	"context"
	"testing"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runtimewire"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type interleavedFeedbackRead struct {
	artifacts.Repository
	beforeRead chan func(context.Context) error
}

func (r interleavedFeedbackRead) DescribeExact(ctx context.Context, scope artifacts.Scope, refs []artifacts.ArtifactRef) ([]contracts.ExactArtifact, error) {
	select {
	case hook := <-r.beforeRead:
		if err := hook(ctx); err != nil {
			return nil, err
		}
	default:
	}
	return r.Repository.DescribeExact(ctx, scope, refs)
}

func TestPostgresResultFeedbackReadsAdmittedExactRevision(t *testing.T) {
	ctx := t.Context()
	pool := isolatedPrivateArtifactPool(t, ctx)
	createPrivateArtifactRun(t, ctx, pool, "run-a")
	repository := interleavedFeedbackRead{Repository: artifactpgtest.NewStorage().Repository(pool), beforeRead: make(chan func(context.Context) error, 1)}
	service := artifacts.NewService(repository)
	store, err := service.Run("run-a")
	if err != nil {
		t.Fatal(err)
	}
	binding := artifacts.ArtifactRef{Namespace: "builder", Name: "report"}
	first, err := store.Write(ctx, binding, artifacts.Payload{MediaType: "application/json", Data: []byte("{}")}, nil)
	if err != nil {
		t.Fatal(err)
	}
	advanced := make(chan contracts.ArtifactRef, 1)
	repository.beforeRead <- func(read context.Context) error {
		next, err := store.Write(read, binding, artifacts.Payload{MediaType: "text/plain", Data: []byte("ok")}, first.Ref.Revision)
		if err == nil {
			advanced <- next.Ref
		}
		return err
	}
	registry := &fakeRegistry{grant: testGrant("run-a")}
	stage := resolved.ResolvedStage{Result: resolved.StageResultContract{Artifacts: map[string]resolved.ArtifactSlot{
		"result": {Required: true, MediaTypes: []string{"text/plain"}, From: &resolved.ArtifactBinding{Namespace: "builder", Name: "report"}}}}}
	registry.grant.ResultFeedback = resolved.NewWorkerResultRequirements(stage, nil)
	client, rpcCtx := allocationRPCFixture(t, &handler{dependencies: Dependencies{Registry: registry, Artifacts: service}})
	check := func(refs []contracts.NamedResultArtifact, kind string, code codes.Code) {
		t.Helper()
		input := new(pb.ResultArtifactCheck)
		if err := runtimewire.EncodeDomain(contracts.ResultArtifactCheck{Artifacts: refs}, input, 1<<20, (1<<20)+1024); err != nil {
			t.Fatal(err)
		}
		reply, err := client.CheckResultArtifacts(rpcCtx, input)
		if status.Code(err) != code {
			t.Fatalf("result check status=%v, want %s", err, code)
		}
		if code == codes.OK && reply.GetKind() != kind {
			t.Fatalf("result check kind=%v, want %s", reply.GetKind(), kind)
		}
	}
	check([]contracts.NamedResultArtifact{}, "missing_required", codes.OK)
	check([]contracts.NamedResultArtifact{{Slot: "result", Artifact: first.Ref}}, "wrong_media", codes.OK)
	next := <-advanced
	check([]contracts.NamedResultArtifact{{Slot: "result", Artifact: next}}, "eligible", codes.OK)
	foreign := first.Ref.Clone()
	foreign.Namespace = "other"
	check([]contracts.NamedResultArtifact{{Slot: "result", Artifact: foreign}}, "", codes.PermissionDenied)
	check([]contracts.NamedResultArtifact{{Slot: "private", Artifact: next}}, "", codes.PermissionDenied)
	repository.beforeRead <- func(context.Context) error {
		registry.mu.Lock()
		registry.grant.WriteFenced = true
		registry.mu.Unlock()
		return nil
	}
	check([]contracts.NamedResultArtifact{{Slot: "result", Artifact: next}}, "", codes.FailedPrecondition)
	check([]contracts.NamedResultArtifact{}, "", codes.FailedPrecondition)
}
