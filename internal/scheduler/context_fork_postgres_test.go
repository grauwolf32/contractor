package scheduler

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestConversationForkWaitsForSourceRelease(t *testing.T) {
	ctx := t.Context()
	root := configtest.CopyWithPolicies(t, "../../testdata/configs")
	for _, role := range []string{"editor", "architect", "writer"} {
		for dest, src := range map[string]string{"agent-templates/fork-" + role + ".yaml": role + ".yaml", "instructions/fork-" + role + ".md": "fork-" + role + ".md"} {
			b, err := os.ReadFile("../../testdata/context-fork/" + src)
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(filepath.Join(root, dest), b, 0600); err != nil {
				t.Fatal(err)
			}
		}
	}
	b, err := os.ReadFile("../../testdata/context-fork/fork.yaml")
	if err != nil {
		t.Fatal(err)
	}
	// Match the credential and input bindings of the placement harness.
	raw := strings.NewReplacer(
		"writer: {template:", "builder: {template:",
		"writer: 32768", "builder: 32768",
		"namespace: writer", "namespace: builder",
		"parameters: {}", "parameters: {objective: {required: false}}",
	).Replace(string(b))
	if err = os.WriteFile(filepath.Join(root, "workflows/fork.yaml"), []byte(raw), 0600); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	w, err := catalog.Workflow("document-branches@1")
	if err != nil {
		t.Fatal(err)
	}
	h := newDeferredPlacementHarness(t, ctx, nil, func(out *resolved.ResolvedWorkflow) { *out = w })
	cipher, err := credentials.NewTokenCipher(bytes.Repeat([]byte{1}, 32))
	if err != nil {
		t.Fatal(err)
	}
	store := h.store.WithInputCipher(cipher)
	h.workers.releaseError = errors.New("source release still pending")
	var source string
	var exact contracts.ArtifactRef
	h.invoker.before = func(ctx context.Context, handle contracts.WorkerHandle) error {
		g, err := h.workers.allocator.GetGrant(handle.AllocationID)
		if err != nil {
			t.Fatal(err)
		}
		a := runstore.CheckpointAssignment{Run: g.RunID, Stage: g.StageExecutionID, Allocation: g.AllocationID, Agent: g.LogicalAgentName, Namespace: g.Namespace, PlannerTimeout: h.scheduler.options.PlannerTimeout}
		if h.invoker.calls > 1 {
			if _, err := h.workers.allocator.GetGrant(source); !errors.Is(err, controlplane.ErrAllocationNotFound) {
				t.Fatal("branch invoked before release")
			}
			if g.Checkpoint == nil || !g.Checkpoint.IsBranch() || !g.Checkpoint.Artifact.SameExact(exact) {
				t.Fatal("changed checkpoint")
			}
			read, err := store.ReadWorkerCheckpoint(ctx, a, exact)
			if err != nil || string(read.Payload.Data) != `{"position":1,"count":2,"excerpts":["source"]}` {
				t.Fatal("branch read", err)
			}
			artifactsRun, err := artifacts.NewService(artifactpgtest.NewStorage().Repository(h.pool)).Run(g.RunID)
			if err != nil {
				t.Fatal(err)
			}
			notes, err := artifactsRun.Write(ctx, contracts.ArtifactRef{Namespace: g.Namespace, Name: "notes"}, artifacts.Payload{MediaType: "text/plain", Data: []byte("notes")}, nil)
			if err != nil {
				t.Fatal(err)
			}
			h.invoker.result.Artifacts = map[string]contracts.ArtifactRef{"notes": notes.Ref}
			h.invoker.result.Summary = "Done"
			h.invoker.pause = nil
			return nil
		}
		source = g.AllocationID
		a.BindingName = contracts.CheckpointBinding(a.Run, a.Stage).Name
		spec := w.Stages[w.EntryStage]
		stage, err := store.GetStageExecution(ctx, a.Stage)
		if err != nil {
			t.Fatal(err)
		}
		ref, err := json.Marshal(stage.StageContext.Artifacts["source"].Artifact)
		if err != nil {
			t.Fatal(err)
		}
		raw := map[string]any{"version": 1, "fork": true, "runId": g.RunID, "source": g.StageExecutionID, "templateDigest": spec.Agents["builder"].Template.Ref.Digest,
			"modelDigest": spec.ExecutionConfig.Agents["builder"].ModelPolicy.Ref.Digest, "invocationId": "worker-postgres-test", "sdkInvocationId": "worker-postgres-test",
			"sessionId": "adk-session-01234567890123456789012345678901", "modelCalls": 1, "toolCalls": 1, "totalTokens": 15,
			"events": json.RawMessage(`[
 {"id":"a","invocation_id":"worker-postgres-test","author":"user","content":{"role":"user","parts":[{"text":"Read and report"}]},"long_running_tool_ids":[]},
 {"id":"b","invocation_id":"worker-postgres-test","author":"contractor_worker","content":{"role":"model","parts":[{"function_call":{"name":"read_input","id":"r","args":{"name":"source"}}}]},"long_running_tool_ids":[]},
 {"id":"c","invocation_id":"worker-postgres-test","author":"contractor_worker","content":{"role":"user","parts":[{"function_response":{"name":"read_input","id":"r","response":{"artifact":` + string(ref) + `,"text":"source","operationId":1}}}]},"long_running_tool_ids":[]}
 ]`)}
		data, err := json.Marshal(raw)
		if err != nil {
			t.Fatal(err)
		}
		receipt, err := store.WriteWorkerCheckpoint(ctx, a, data)
		if err != nil {
			t.Fatal("upload", err)
		}
		h.invoker.result.Artifacts = map[string]contracts.ArtifactRef{}
		h.invoker.result.Summary = contracts.ForkSummary
		exact = receipt.Ref
		h.invoker.pause = &exact
		return nil
	}
	claim := func(want error) {
		t.Helper()
		worked, err := h.scheduler.progressOneClaim(ctx, resolved.LaneClassModel, nil)
		if !worked || !errors.Is(err, want) {
			t.Fatalf("claim worked=%t error=%v, want %v", worked, err, want)
		}
	}
	claim(nil)
	allocations := h.workers.allocator
	if len(allocations.grants) != 1 || h.workers.releaseCalls != 1 {
		t.Fatal("expected incomplete release")
	}
	claim(ErrDeferred)
	if h.invoker.calls != 1 || allocations.reserveCalls != 1 {
		t.Fatal("reserved a second slot before source release")
	}
	h.workers.releaseError = nil
	if worked, err := h.scheduler.recoverTerminalRelease(ctx); err != nil || !worked {
		t.Fatal("release recovery", err)
	}
	claim(nil)
	r, err := store.GetRun(ctx, "run-1")
	if err != nil || r.WorkerCheckpoint == nil || r.WorkerCheckpoint.Fork == nil || r.WorkerCheckpoint.Fork.Position != 2 || h.invoker.calls != 2 {
		t.Fatal("first branch did not advance once", err)
	}
}
