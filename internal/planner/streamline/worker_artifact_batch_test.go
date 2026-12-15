package streamline

import (
	"context"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
)

type workerReadCounter struct {
	artifacts.Repository
	batches []int
	singles int
}

func (r *workerReadCounter) ResolveBindings(ctx context.Context, scope artifacts.Scope, refs []contracts.ArtifactRef) ([]contracts.ExactArtifact, error) {
	r.batches = append(r.batches, len(refs))
	return r.Repository.ResolveBindings(ctx, scope, refs)
}
func (r *workerReadCounter) Metadata(ctx context.Context, scope artifacts.Scope, ref contracts.ArtifactRef) (artifacts.Metadata, error) {
	r.singles++
	return r.Repository.Metadata(ctx, scope, ref)
}

func TestPostgresWorkerArtifactBatches(t *testing.T) {
	ctx := t.Context()
	pool := isolatedStreamlinePool(t, ctx)
	storage := artifactpgtest.NewStorage()
	createPreparingStreamlineStage(t, ctx, runstore.NewPostgresStore(pool, storage))
	reads := &workerReadCounter{Repository: storage.Repository(pool)}
	service := artifacts.NewService(reads)
	store, err := service.Run("run-1")
	if err != nil {
		t.Fatal(err)
	}
	refs := make(map[string]contracts.ArtifactRef, contracts.MaxWorkerResultArtifacts)
	for i := range contracts.MaxWorkerResultArtifacts {
		name := fmt.Sprintf("item%03d", i)
		value, err := store.Write(ctx, contracts.ArtifactRef{Namespace: "builder", Name: name}, artifacts.Payload{MediaType: "text/plain", Data: []byte(name)}, nil)
		if err != nil {
			t.Fatal(err)
		}
		refs[name] = value.Ref
	}
	inspector, err := planner.NewArtifactServiceInspector(service)
	if err != nil {
		t.Fatal(err)
	}
	p := &streamlinePlanner{
		inspector: inspector, invocation: planner.Invocation{RunID: "run-1"}, deadline: time.Now().Add(time.Minute),
		request: contracts.StageContentRequest{APIVersion: contracts.APIVersion, Parameters: map[string]string{}, Artifacts: refs},
	}
	subtask := planner.PlannerSubtask{ID: "0", Objective: "Check results", Instructions: "Read inputs"}
	result := contracts.WorkerResult{SubtaskID: "0", Result: "Complete", Artifacts: refs}
	check := func() {
		t.Helper()
		if reads.singles != 0 || !slices.Equal(reads.batches, []int{32, 32, 32, 32}) {
			t.Fatalf("metadata singles=%d batches=%v", reads.singles, reads.batches)
		}
		reads.batches = nil
	}
	if failure := p.validateWorkerResult(ctx, result); failure != nil {
		t.Fatal(failure)
	}
	check()
	if _, failure := p.workerRequest(ctx, subtask); failure != nil {
		t.Fatal(failure)
	}
	check()
	refs["item034"] = exactRef("builder", "absent", "missing")
	if failure := p.validateWorkerResult(ctx, result); failure == nil || failure.Retryable || failure.Code != "invalid_worker_result" {
		t.Fatalf("missing result: %+v", failure)
	}
	if !slices.Equal(reads.batches, []int{32, 32}) || reads.singles != 0 {
		t.Fatalf("read past missing reference: %v, singles=%d", reads.batches, reads.singles)
	}
	if _, failure := p.workerRequest(ctx, subtask); failure == nil || failure.Retryable || failure.Code != "worker_request_invalid" {
		t.Fatalf("missing input: %+v", failure)
	}
}
