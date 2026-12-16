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
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/operations"
	"github.com/grauwolf32/contractor/internal/operations/humaninput"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
)

func TestWorkerCheckpointReplayAndTransfer(t *testing.T) {
	runWorkerCheckpoint(t, "")
}

func TestSharedLiveAuthorDelayedModelProjection(t *testing.T) {
	for _, mode := range []string{"live-projection", "projection", "abandoned-projection"} {
		t.Run(mode, func(t *testing.T) { runWorkerCheckpoint(t, mode) })
	}
}

func TestSharedLiveAuthorReply(t *testing.T) {
	for _, mode := range []string{"live", "live-short"} {
		t.Run(mode, func(t *testing.T) { runWorkerCheckpoint(t, mode) })
	}
}

func TestLiveAuthor(t *testing.T) {
	for _, mode := range []string{"live-cancel", "live-expire", "live-expired-answer", "live-restart", "live-lease", "live-release-recovery", "live-boundary", "live-admitted", "live-active-expired", "live-capacity", "live-release-expired", "live-release-answered"} {
		t.Run(mode, func(t *testing.T) { runWorkerCheckpoint(t, mode) })
	}
}

func TestCheckpointRecovery(t *testing.T) {
	for _, fault := range []string{"completion", "abandoned", "upload-cancel", "checkpoint-tamper", "accepted", "waiting", "release", "cancel", "expired", "tamper", "answered-cancel", "answer-transfer", "resume", "receiver", "terminal"} {
		t.Run(fault, func(t *testing.T) { runWorkerCheckpoint(t, fault) })
	}
}

type checkpointCompletionFault struct{ *PostgresPersistence }

func (p checkpointCompletionFault) EnterFinalizingWithResult(context.Context, runstore.EnterFinalizingParams) error {
	return errStagePilotLostAcknowledgement
}

func runWorkerCheckpoint(t *testing.T, fault string) {
	ctx := t.Context()
	live := strings.HasPrefix(fault, "live")
	same := live && fault != "live-expire" && fault != "live-restart" && fault != "live-lease" && fault != "live-boundary" && fault != "live-release-recovery"
	root := configtest.CopyWithPolicies(t, "../../testdata/configs")
	for dir, file := range map[string]string{"instructions": "question-writer.md", "agent-templates": "question-writer.yaml", "workflows": "author.yaml"} {
		b, err := os.ReadFile("../../testdata/human-input/" + file)
		if err != nil {
			t.Fatal(err)
		}
		if file == "author.yaml" && fault == "live-short" {
			b = bytes.Replace(b, []byte("timeoutSeconds: 3600"), []byte("timeoutSeconds: 90"), 1)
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
	if live {
		h.scheduler.options.AskHumanHold = 5 * time.Minute
	}
	h.scheduler.options.AuthorWaits = store
	h.scheduler.options.ConfirmAuthorLease = func(a controlplane.Reservation) (controlplane.Reservation, error) {
		if fault == "live-lease" {
			return a, controlplane.ErrAllocationLost
		}
		return a, nil
	}
	storage := artifactpgtest.NewStorage()
	ops, err := operations.NewRegistry(humaninput.New(h.pool, storage, cipher))
	if err != nil {
		t.Fatal(err)
	}
	h.scheduler.options.ServerOperations = ops
	h.scheduler.allocator = checkpointSlot{h.workers.allocator}
	final := h.invoker.result.Clone()
	var exact contracts.ArtifactRef
	var sender, receiver runstore.CheckpointAssignment
	var original []byte
	h.invoker.before = func(ctx context.Context, handle contracts.WorkerHandle) error {
		g, err := h.workers.allocator.GetGrant(handle.AllocationID)
		if err != nil {
			t.Fatal(err)
		}
		a := runstore.CheckpointAssignment{Run: g.RunID, Stage: g.StageExecutionID, Allocation: g.AllocationID, Agent: g.LogicalAgentName, Namespace: g.Namespace, PlannerTimeout: h.scheduler.options.PlannerTimeout}
		if g.AskHuman == nil {
			t.Fatal("missing policy")
		}
		// Model success is delivered independently of the Scheduler's next
		// projection. Keep the prior reason on disk through upload or read.
		if strings.HasSuffix(fault, "projection") {
			if err := h.scheduler.persistence.ReconcileModelWait(ctx, a.Run, a.Stage, "gateway_timeout"); err != nil {
				t.Fatal(err)
			}
		}
		if h.invoker.calls == 1 {
			a.BindingName = contracts.CheckpointBinding(a.Run, a.Stage).Name
			if err := store.CheckCheckpointWriter(ctx, a); err != nil {
				t.Fatal("checkpoint header rejected", err)
			}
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
			original = data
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
			receiver = a
			if same {
				if g.Checkpoint != nil || sender.Allocation != g.AllocationID || sender.Stage != g.StageExecutionID {
					t.Fatal("lost original allocation")
				}
			} else {
				if g.Checkpoint == nil || !exact.SameExact(g.Checkpoint.Artifact) || g.AllocationID == sender.Allocation {
					t.Fatal("changed pin")
				}
				if _, err := store.ReadWorkerCheckpoint(ctx, sender, exact); !errors.Is(err, runstore.ErrInvalid) {
					t.Fatal("stale sender", err)
				}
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
			if same {
				current, err := store.GetRun(ctx, a.Run)
				if err != nil || current.InputStageID == nil || current.InputActiveUntil == nil || !current.InputActiveUntil.Equal(h.invoker.deadlines[1]) {
					t.Fatal("resumed deadline drift", err)
				}
				fixture := contractstest.ReadFile(t, "api", "testdata", "v1alpha1", "worker-live-reply.json")
				expected := bytes.Replace(bytes.TrimSpace(fixture), []byte("req1"), []byte(*current.InputStageID), 1)
				if !bytes.Equal(body.Payload.Data, expected) {
					t.Fatal("unexpected live reply payload")
				}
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
	pg := h.scheduler.persistence.(*PostgresPersistence)
	restart := func() {
		t.Helper()
		s := h.scheduler
		h.scheduler, err = New(h.store, pg, s.artifacts, s.allocator, s.workers, s.planners, s.options)
		if err != nil {
			t.Fatal(err)
		}
	}
	inject := func(p AtomicPersistence) {
		t.Helper()
		h.scheduler.persistence = p
		if worked, err := h.scheduler.RunOnce(ctx); !worked || !errors.Is(err, errStagePilotLostAcknowledgement) {
			t.Fatalf("missing fault: %t %v", worked, err)
		}
		restart()
	}
	verifyClosed := func(state runstore.WorkflowRunState) {
		t.Helper()
		if got := run(); got.State != state || got.WorkerCheckpoint != nil || got.AwaitingInput || got.SchedulerClaim != nil {
			t.Fatalf("unexpected end %s %v", got.State, got.StateReason)
		}
		if _, err := h.scheduler.recoverTerminalRelease(ctx); err != nil {
			t.Fatal(err)
		}
		var ok bool
		if err := h.pool.QueryRow(ctx, `SELECT input_body IS NULL AND input_key_id IS NULL AND NOT EXISTS
   (SELECT 1 FROM artifact_binding_revisions WHERE scope_id='run-1' AND namespace='checkpoints' AND hold_count<>0)
   FROM workflow_runs WHERE run_id='run-1'`).Scan(&ok); err != nil || !ok || len(h.workers.allocator.grants) != 0 {
			t.Fatal("dangling generation", err)
		}
		if _, err := store.WriteWorkerCheckpoint(ctx, sender, original); err == nil {
			t.Fatal("late sender")
		}
		if receiver.Allocation != "" {
			if _, err := store.ReadWorkerCheckpoint(ctx, receiver, exact); err == nil {
				t.Fatal("late receiver")
			}
		}
	}
	if fault == "live-capacity" {
		// Independent operation waits consume the owner limit without a checkpoint.
		_, err = h.pool.Exec(ctx, `INSERT INTO workflow_runs (
 run_id,owner_id,workflow_name,workflow_version,workflow_schema_version,workflow_snapshot,parameters,runtime_labels,runtime_config_snapshot,
 state,state_reason_code,created_at,updated_at,started_at,scheduler_deferred,scheduler_lane_class,
 input_stage_id,input_expires_at,input_remaining_us,input_key_id,input_body)
 SELECT 'other-'||i,owner_id,workflow_name,workflow_version,workflow_schema_version,workflow_snapshot,parameters,runtime_labels,runtime_config_snapshot,
 'running','queued',created_at,updated_at,created_at,false,'tool',
 'wait-'||i,clock_timestamp()+interval '1 hour',5000000,'sha256:'||repeat('a',64),repeat('a',40)::bytea
 FROM workflow_runs CROSS JOIN generate_series(1,32) i WHERE run_id='run-1'`)
		if err != nil {
			t.Fatal(err)
		}
		step()
		verifyClosed(runstore.RunFailed)
		if run().StateReason.Code != "human_input_capacity" {
			t.Fatal(run().StateReason)
		}
		return
	}
	if live {
		step()
		held("holding")
		r := run()
		if r.State != runstore.RunRunning || !r.AwaitingInput || r.InputActiveUntil != nil || r.SchedulerClaim != nil || len(h.workers.allocator.grants) != 1 || h.workers.releaseCalls != 0 {
			t.Fatal("incorrect parked resources")
		}
		q, err := store.PendingInput(ctx, r.OwnerID, r.RunID)
		if err != nil {
			t.Fatal(err)
		}
		offset := 3300 * time.Second
		if fault == "live-short" {
			offset = 0
		}
		if q.ExpiresAt.Sub(time.UnixMicro(r.WorkerCheckpoint.HoldUntilUS)) != offset {
			t.Fatal("different clock origins")
		}
		if worked, err := h.scheduler.progressClaim(ctx, resolved.LaneClassModel, nil, true); worked || err != nil {
			t.Fatal("claimed early", err)
		}
		if fault == "live-cancel" {
			if _, err = store.RequestRunCancellation(ctx, r.RunID, runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: time.Now()}); err != nil {
				t.Fatal(err)
			}
			step()
			verifyClosed(runstore.RunCancelled)
			return
		}
		delayedRelease := fault == "live-release-expired" || fault == "live-release-answered"
		if fault == "live-expire" || fault == "live-expired-answer" || fault == "live-release-recovery" || delayedRelease {
			if delayedRelease {
				h.workers.releaseError = errors.New("release unavailable")
			}
			if fault == "live-expired-answer" || fault == "live-release-expired" {
				if _, err = store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: r.OwnerID, Paused: true}); err != nil {
					t.Fatal(err)
				}
			}
			if _, err = h.pool.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=jsonb_set(worker_checkpoint,'{holdUntilUs}','1'::jsonb) WHERE run_id='run-1'`); err != nil {
				t.Fatal(err)
			}
			if fault == "live-release-recovery" {
				h.scheduler.persistence = &repeatProgressionFault{PostgresPersistence: pg, mode: "before"}
				if worked, err := h.scheduler.progressClaim(ctx, resolved.LaneClassModel, nil, true); !worked || !errors.Is(err, errStagePilotLostAcknowledgement) {
					t.Fatal("missing fault", err)
				}
				held("accepted")
				restart()
			}
			if worked, err := h.scheduler.progressClaim(ctx, resolved.LaneClassModel, nil, true); !worked || err != nil {
				t.Fatal("expiry", err)
			}
			held("waiting")
			if delayedRelease {
				if len(h.workers.allocator.grants) != 1 {
					t.Fatal("expected outstanding release")
				}
				claim := func() error {
					worked, err := h.scheduler.progressOneClaim(ctx, run().SchedulerLaneClass, nil)
					if !worked {
						t.Fatal("expected a claim", err)
					}
					return err
				}
				code := "human_input_expired"
				if fault == "live-release-answered" {
					code = "stage_deadline_exceeded"
					if _, err := store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "answer", runstore.InputReply{RequestID: q.RequestID, Choice: "both"}); err != nil {
						t.Fatal(err)
					}
					if err := claim(); !errors.Is(err, ErrDeferred) || run().InputActiveUntil == nil {
						t.Fatal("expected active wait for release", err)
					}
					_, err = h.pool.Exec(ctx, `UPDATE workflow_runs SET input_answered_at=clock_timestamp()-interval '2 seconds',input_active_until=clock_timestamp()-interval '1 second' WHERE run_id='run-1'`)
				} else {
					_, err = h.pool.Exec(ctx, `UPDATE workflow_runs SET input_expires_at=clock_timestamp()-interval '1 second' WHERE run_id='run-1'`)
				}
				if err != nil {
					t.Fatal(err)
				}
				if err := claim(); err != nil {
					t.Fatal("expired wait deferred", err)
				}
				h.workers.releaseError = nil
				verifyClosed(runstore.RunFailed)
				if run().StateReason.Code != code || h.invoker.calls != 1 {
					t.Fatal(run().StateReason, h.invoker.calls)
				}
				return
			}
			after, err := store.PendingInput(ctx, r.OwnerID, r.RunID)
			if err != nil || after.RequestID != q.RequestID || !after.ExpiresAt.Equal(q.ExpiresAt) || len(h.workers.allocator.grants) != 0 {
				t.Fatal("deadline or slot after expiry", err)
			}
			if fault == "live-expired-answer" {
				if _, err = h.pool.Exec(ctx, `UPDATE workflow_runs SET input_expires_at=clock_timestamp()-interval '1 second' WHERE run_id='run-1'`); err != nil {
					t.Fatal(err)
				}
				step()
				verifyClosed(runstore.RunFailed)
				if run().StateReason.Code != "human_input_expired" {
					t.Fatal(run().StateReason)
				}
				return
			}
		}
		if fault == "live" {
			// Age the original admission past its deadline after opening.
			// The local continuation has only the independently saved allowance.
			if _, err = h.pool.Exec(ctx, `UPDATE stage_executions SET admitted_at=admitted_at-interval '2 days' WHERE stage_execution_id=$1`, sender.Stage); err != nil {
				t.Fatal(err)
			}
		}
		if fault == "live-restart" {
			restart()
		}
		reply := runstore.InputReply{RequestID: q.RequestID, Choice: "both"}
		if _, err = store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "live-answer", reply); err != nil {
			t.Fatal(err)
		}
		if fault == "live-boundary" {
			// The answer committed first but the hold expired before local admission.
			if _, err = h.pool.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=jsonb_set(worker_checkpoint,'{holdUntilUs}',to_jsonb((extract(epoch from statement_timestamp())*1000000)::bigint)) WHERE run_id='run-1'`); err != nil {
				t.Fatal(err)
			}
		}
		if fault == "live-admitted" || fault == "live-active-expired" {
			claimed, err := store.ClaimRunnableRun(ctx, "first", time.Minute, nil, r.SchedulerLaneClass)
			if err != nil || claimed.InputActiveUntil == nil {
				t.Fatal("first admission", err)
			}
			if fault == "live-active-expired" {
				if _, err = h.pool.Exec(ctx, `UPDATE workflow_runs SET input_answered_at=clock_timestamp()-interval '2 seconds',input_active_until=clock_timestamp()-interval '1 second' WHERE run_id='run-1'`); err != nil {
					t.Fatal(err)
				}
			} else if ok, err := store.AdmitAuthor(ctx, r.RunID, sender.Stage, "first", q.RequestID); err != nil || !ok {
				t.Fatal("admission", err)
			}
			if err = store.ReleaseRunClaim(ctx, r.RunID, "first"); err != nil {
				t.Fatal(err)
			}
			if fault == "live-admitted" {
				restart()
			}
			step()
			verifyClosed(runstore.RunFailed)
			if h.invoker.calls != 1 {
				t.Fatal("dispatched twice")
			}
			return
		}
		if !same {
			if fault != "live-expire" && fault != "live-release-recovery" {
				step()
			}
			held("waiting")
			step()
			held("resume")
		}
		step()
		verifyClosed(runstore.RunSucceeded)
		if h.invoker.calls != 2 || (same && h.workers.releaseCalls != 1) || (!same && h.workers.releaseCalls != 2) {
			t.Fatal("unexpected allocation lifecycle")
		}
		if replay, err := store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "live-answer", reply); err != nil || !replay.Replayed {
			t.Fatal("receipt lost", err)
		}
		return
	}
	switch fault {
	case "completion", "abandoned", "abandoned-projection", "upload-cancel":
		inject(checkpointCompletionFault{pg})
		held("uploaded")
		if run().AwaitingInput {
			t.Fatal("upload opened a question")
		}
		if fault == "upload-cancel" {
			if _, err := store.RequestRunCancellation(ctx, "run-1", runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: time.Now()}); err != nil {
				t.Fatal(err)
			}
			if _, err := store.WriteWorkerCheckpoint(ctx, sender, original); err == nil {
				t.Fatal("cancelled grant replay")
			}
			step()
			verifyClosed(runstore.RunCancelled)
			return
		}
		if fault == "abandoned" || fault == "abandoned-projection" {
			if fault == "abandoned-projection" && run().State != runstore.RunWaiting {
				t.Fatal("lost delayed model projection")
			}
			if _, err := store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: run().OwnerID, Paused: true}); err != nil {
				t.Fatal(err)
			}
			if err := h.scheduler.expireWorkerUpload(ctx); err != nil {
				t.Fatal(err)
			}
			held("uploaded")
			if _, err := h.pool.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=jsonb_set(worker_checkpoint,'{deadlineUs}','1') WHERE run_id='run-1'`); err != nil {
				t.Fatal(err)
			}
			restart()
			// A saved completion cannot win after the durable upload deadline.
			if err := pgx.BeginFunc(ctx, h.pool, func(tx pgx.Tx) error {
				return runstore.NewPostgresTxStore(tx, storage).AcceptWorkerPause(ctx, "run-1", runstore.EnterFinalizingParams{
					StageExecutionID: sender.Stage, ActiveDeadline: time.Now().Add(time.Hour), Candidate: h.invoker.result, Pause: &contracts.WorkerPause{InvocationID: "worker-postgres-test", Artifact: exact},
				})
			}); !errors.Is(err, runstore.ErrInvalid) {
				t.Fatal("expired acceptance", err)
			}
			if err := h.scheduler.expireWorkerUpload(ctx); err != nil {
				t.Fatal(err)
			}
			if err := h.scheduler.expireWorkerUpload(ctx); err != nil {
				t.Fatal(err)
			}
			verifyClosed(runstore.RunFailed)
			if h.invoker.calls != 1 {
				t.Fatal("retried abandoned producer")
			}
			return
		}
		step()
	case "accepted":
		inject(&repeatProgressionFault{PostgresPersistence: pg, mode: "before"})
		held("accepted")
		if run().AwaitingInput {
			t.Fatal("accepted snapshot opened a question")
		}
		// Attempt the same transfer under a disposable claim, then lose the transaction.
		rollback := errors.New("rollback")
		if err := pgx.BeginFunc(ctx, h.pool, func(tx pgx.Tx) error {
			if _, err := tx.Exec(ctx, `UPDATE workflow_runs SET scheduler_claim_id='rollback',scheduler_claimed_at=clock_timestamp(),scheduler_claim_expires_at=clock_timestamp()+interval '1 minute' WHERE run_id='run-1'`); err != nil {
				return err
			}
			if err := runstore.NewPostgresTxStore(tx, storage).AdvanceWorkerCheckpoint(ctx, "run-1", sender.Stage, "uncommitted"); err != nil {
				return err
			}
			return rollback
		}); !errors.Is(err, rollback) {
			t.Fatal(err)
		}
		held("accepted")
		step()
	case "waiting":
		inject(&repeatProgressionFault{PostgresPersistence: pg, mode: "after"})
		if _, err := h.scheduler.recoverTerminalRelease(ctx); err != nil {
			t.Fatal(err)
		}
	case "release":
		lost := &releasePilotLostMarkerReply{Store: h.scheduler.store}
		h.scheduler.store = lost
		if worked, err := h.scheduler.RunOnce(ctx); !worked || !lost.lost || err != nil && !errors.Is(err, errReleasePilotMarkerReply) {
			t.Fatalf("release reply %t %v", worked, err)
		}
		restart()
		if worked, err := h.scheduler.recoverTerminalRelease(ctx); err != nil || worked {
			t.Fatal("completed release repeated", err)
		}
	default:
		step()
	}
	held("waiting")
	if fault == "completion" || fault == "accepted" {
		// A production lane can run before the independent release monitor.
		worked, err := h.scheduler.progressOneClaim(ctx, run().SchedulerLaneClass, nil)
		if !worked || err != nil && !errors.Is(err, ErrDeferred) {
			t.Fatal(err)
		}
		if run().AwaitingInput {
			t.Fatal("opened before release")
		}
		if worked, err := h.scheduler.recoverTerminalRelease(ctx); err != nil || !worked {
			t.Fatal("source cleanup", err)
		}
	}
	if run().AwaitingInput || len(h.workers.allocator.grants) != 0 {
		t.Fatal("slot not released before question")
	}
	if fault == "checkpoint-tamper" {
		// Metadata is authenticated together with the private ciphertext.
		if _, err := h.pool.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=jsonb_set(worker_checkpoint,'{digest}',to_jsonb('sha256:'||repeat('0',64))) WHERE run_id='run-1'`); err != nil {
			t.Fatal(err)
		}
		step()
		verifyClosed(runstore.RunFailed)
		if h.invoker.calls != 1 {
			t.Fatal("corrupt snapshot reached consumer")
		}
		return
	}
	step()
	held("waiting")
	r := run()
	q, err := store.PendingInput(ctx, r.OwnerID, r.RunID)
	if err != nil || q == nil || q.Question != "Private one?" {
		t.Fatal("missing private question", err)
	}
	reply := runstore.InputReply{RequestID: q.RequestID, Choice: "both"}
	cancel := func() {
		if _, err := store.RequestRunCancellation(ctx, r.RunID, runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: time.Now()}); err != nil {
			t.Fatal(err)
		}
	}
	if fault == "tamper" {
		if _, err := h.pool.Exec(ctx, `UPDATE workflow_runs SET input_body=set_byte(input_body,0,get_byte(input_body,0)#1) WHERE run_id='run-1'`); err != nil {
			t.Fatal(err)
		}
		if _, err := store.PendingInput(ctx, r.OwnerID, r.RunID); !errors.Is(err, runstore.ErrInputUnavailable) {
			t.Fatal("tampered form", err)
		}
		if _, err := store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "key", reply); !errors.Is(err, runstore.ErrInputUnavailable) {
			t.Fatal("tampered reply", err)
		}
		cancel()
		step()
		verifyClosed(runstore.RunCancelled)
		return
	}
	if fault == "expired" || fault == "cancel" {
		want := runstore.RunCancelled
		if fault == "cancel" {
			cancel()
		} else {
			if _, err := h.pool.Exec(ctx, `UPDATE workflow_runs SET input_expires_at=clock_timestamp()-interval '1 second' WHERE run_id='run-1'`); err != nil {
				t.Fatal(err)
			}
			want = runstore.RunFailed
		}
		step()
		verifyClosed(want)
		if _, err := store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "key", reply); !errors.Is(err, runstore.ErrConflict) {
			t.Fatal("late answer", err)
		}
		return
	}
	if _, err := store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "key", reply); err != nil {
		t.Fatal(err)
	}
	held("waiting")
	restart()
	if fault == "answered-cancel" {
		cancel()
		step()
		verifyClosed(runstore.RunCancelled)
		if got, err := store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "key", reply); err != nil || !got.Replayed {
			t.Fatal("receipt lost", err)
		}
		return
	}
	switch fault {
	case "answer-transfer":
		inject(&repeatProgressionFault{PostgresPersistence: pg, mode: "before"})
		held("waiting")
		step()
	case "resume":
		inject(&repeatProgressionFault{PostgresPersistence: pg, mode: "after"})
	default:
		step()
	}
	held("resume")
	limit := run().InputActiveUntil
	switch fault {
	case "receiver":
		inject(checkpointCompletionFault{pg})
		held("resume")
		step()
	case "terminal":
		inject(&repeatProgressionFault{PostgresPersistence: pg, mode: "after"})
	default:
		step()
	}
	verifyClosed(runstore.RunSucceeded)
	stages, err := store.ListStageExecutions(ctx, r.RunID)
	if err != nil || len(stages) != 3 || h.invoker.calls != 2 || h.workers.releaseCalls != 2 {
		t.Fatal("duplicate target", err)
	}
	if got, err := store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "key", reply); err != nil || !got.Replayed {
		t.Fatal("terminal receipt", err)
	}
	if _, err := store.AnswerHumanInput(ctx, r.OwnerID, r.RunID, "other", reply); !errors.Is(err, runstore.ErrConflict) {
		t.Fatal("late decision", err)
	}
	if run().State != runstore.RunSucceeded || run().WorkerCheckpoint != nil || len(h.invoker.deadlines) != 2 || h.invoker.deadlines[1].After(*limit) {
		t.Fatal("incorrect completion", run().State, run().StateReason)
	}
}
