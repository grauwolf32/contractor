package scheduler

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/operations"
	"github.com/grauwolf32/contractor/internal/operations/humaninput"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestWorkerCheckpointReplayAndTransfer(t *testing.T) {
	ctx := t.Context()
	root := configtest.CopyWithPolicies(t, "../../testdata/configs")
	for dir, file := range map[string]string{"instructions": "question-writer.md", "agent-templates": "question-writer.yaml", "workflows": "author.yaml"} {
		b, err := os.ReadFile("../../testdata/human-input/" + file)
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(root, dir, file), b, 0600); err != nil {
			t.Fatal(err)
		}
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	w, err := catalog.Workflow("ask-author@1")
	if err != nil {
		t.Fatal(err)
	}
	h := newDeferredPlacementHarness(t, ctx, nil, func(out *resolved.ResolvedWorkflow) { *out = w })
	cipher, err := credentials.NewTokenCipher(bytes.Repeat([]byte{1}, 32))
	if err != nil {
		t.Fatal(err)
	}
	store := h.store.WithInputCipher(cipher)
	storage := artifactpgtest.NewStorage()
	ops, err := operations.NewRegistry(humaninput.New(h.pool, storage, cipher))
	if err != nil {
		t.Fatal(err)
	}
	h.scheduler.options.ServerOperations = ops
	h.scheduler.allocator = checkpointSlot{h.workers.allocator}
	final := h.invoker.result.Clone()
	var exact contracts.ArtifactRef
	var sender runstore.CheckpointAssignment
	h.invoker.before = func(ctx context.Context, handle contracts.WorkerHandle) error {
		g, err := h.workers.allocator.GetGrant(handle.AllocationID)
		if err != nil {
			t.Fatal(err)
		}
		a := runstore.CheckpointAssignment{Run: g.RunID, Stage: g.StageExecutionID, Allocation: g.AllocationID, Agent: g.LogicalAgentName, Namespace: g.Namespace}
		if g.AskHuman == nil {
			t.Fatal("missing policy")
		}
		if h.invoker.calls == 1 {
			sender = a
			if g.Checkpoint != nil {
				t.Fatal("unexpected checkpoint")
			}
			spec := w.Stages[w.EntryStage]
			raw := map[string]any{"version": 1, "runId": g.RunID, "source": g.StageExecutionID, "templateDigest": spec.Agents["builder"].Template.Ref.Digest,
				"modelDigest": spec.ExecutionConfig.Agents["builder"].ModelPolicy.Ref.Digest, "invocationId": "worker-postgres-test", "sdkInvocationId": "worker-postgres-test",
				"sessionId": "adk-session-01234567890123456789012345678901", "question": "Private one?", "operationId": 1, "modelCalls": 1, "toolCalls": 1, "totalTokens": 15,
				"events": json.RawMessage(`[
 {"id":"a","invocation_id":"worker-postgres-test","author":"user","content":{"role":"user","parts":[{"text":"Read and report"}]},"long_running_tool_ids":[]},
 {"id":"b","invocation_id":"worker-postgres-test","author":"contractor_worker","content":{"role":"model","parts":[{"function_call":{"name":"ask_human","id":"q","args":{"question":"Private one?"}}}]},"long_running_tool_ids":["q"]}
 ]`)}
			data, _ := json.Marshal(raw)
			if _, err := store.WriteWorkerCheckpoint(ctx, a, make([]byte, runstore.MaxCheckpointBytes+1)); !errors.Is(err, runstore.ErrInvalid) {
				t.Fatal(err)
			}
			for i := range 2 {
				receipt, err := store.WriteWorkerCheckpoint(ctx, a, data)
				if err != nil {
					t.Fatal(err)
				}
				if i == 1 && !exact.SameExact(receipt.Ref) {
					t.Fatal("changed revision")
				}
				exact = receipt.Ref.Clone()
			}
			other := a
			other.Allocation = "other"
			if _, err := store.WriteWorkerCheckpoint(ctx, other, data); !errors.Is(err, runstore.ErrInvalid) {
				t.Fatal("foreign upload", err)
			}
			if _, err := store.WriteWorkerCheckpoint(ctx, a, bytes.Replace(data, []byte("Private one"), []byte("Changed"), 1)); !errors.Is(err, runstore.ErrConflict) {
				t.Fatal("different upload", err)
			}
			if _, err := store.ReadWorkerCheckpoint(ctx, a, exact); !errors.Is(err, runstore.ErrInvalid) {
				t.Fatal("producer read", err)
			}
			scope, _ := artifacts.RunScope(g.RunID)
			saved, err := storage.Repository(h.pool).Read(ctx, scope, exact)
			if err != nil || bytes.Contains(saved.Payload.Data, []byte("Private one")) {
				t.Fatal("checkpoint encryption", err)
			}
			h.invoker.result.Artifacts = map[string]contracts.ArtifactRef{}
			h.invoker.result.Summary = contracts.PauseSummary
			h.invoker.pause = &exact
		} else {
			if g.Checkpoint == nil || !exact.SameExact(g.Checkpoint.Artifact) || g.AllocationID == sender.Allocation {
				t.Fatal("changed pin")
			}
			if _, err := store.ReadWorkerCheckpoint(ctx, sender, exact); !errors.Is(err, runstore.ErrInvalid) {
				t.Fatal("stale sender", err)
			}
			wrong := exact.Clone()
			*wrong.Revision = "other"
			if _, err := store.ReadWorkerCheckpoint(ctx, a, wrong); !errors.Is(err, runstore.ErrInvalid) {
				t.Fatal("wrong pin", err)
			}
			body, err := store.ReadWorkerCheckpoint(ctx, a, exact)
			if err != nil || !bytes.Contains(body.Payload.Data, []byte(`"answer":"both"`)) {
				t.Fatal("resume", err)
			}
			h.invoker.pause = nil
			h.invoker.result = final
		}
		return nil
	}
	step := func() {
		t.Helper()
		if worked, err := h.scheduler.RunOnce(ctx); !worked || err != nil {
			t.Fatalf("step %t %v", worked, err)
		}
	}
	run := func() runstore.WorkflowRun {
		t.Helper()
		r, err := store.GetRun(ctx, "run-1")
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	held := func(phase string) {
		t.Helper()
		r := run()
		if r.WorkerCheckpoint == nil || r.WorkerCheckpoint.Phase != phase || !r.WorkerCheckpoint.Artifact.SameExact(exact) {
			t.Fatalf("expected %s, got %v %v", phase, r.State, r.StateReason)
		}
		var count int
		if err := h.pool.QueryRow(ctx, `SELECT hold_count FROM artifact_binding_revisions WHERE scope_id='run-1' AND namespace=$1`, exact.Namespace).Scan(&count); err != nil || count != 1 {
			t.Fatal("wrong hold", count, err)
		}
	}
	step()
	held("waiting")
	if run().AwaitingInput || len(h.workers.allocator.grants) != 0 {
		t.Fatal("slot not released before question")
	}
	step()
	held("waiting")
	r := run()
	q, err := store.PendingInput(ctx, r.OwnerID, r.RunID)
	if err != nil || q == nil || q.Question != "Private one?" {
		t.Fatal("missing private question", err)
	}
	if _, err = store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "key", runstore.InputReply{RequestID: q.RequestID, Choice: "both"}); err != nil {
		t.Fatal(err)
	}
	step()
	held("resume")
	limit := run().InputActiveUntil
	step()
	if run().State != runstore.RunSucceeded || run().WorkerCheckpoint != nil || len(h.invoker.deadlines) != 2 || h.invoker.deadlines[1].After(*limit) {
		t.Fatal("incorrect completion", run().State, run().StateReason)
	}
}
