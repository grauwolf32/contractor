package scheduler

import (
	"bytes"
	"errors"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/operations"
	"github.com/grauwolf32/contractor/internal/operations/humaninput"
	"github.com/grauwolf32/contractor/internal/operations/transform"
	"github.com/grauwolf32/contractor/internal/rundeletion"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestHumanInputProgression(t *testing.T) {
	for _, mode := range []string{"both", "json", "markdown", "cancel", "expired", "missing-key", "race"} {
		t.Run(mode, func(t *testing.T) {
			ctx := t.Context()
			h := newSelectionHarness(t, `{"openapi":"3.1.0","paths":{"/sample":{"get":{}}}}`, "choose-format@1", []string{"../../../api/testdata/human-input/workflow.yaml"})
			cipher, err := credentials.NewTokenCipher(bytes.Repeat([]byte{1}, 32))
			if err != nil {
				t.Fatal(err)
			}
			if mode == "missing-key" {
				cipher = nil
			}
			storage := artifactpgtest.NewStorage()
			registry, err := operations.NewRegistry(append(transform.Modules(h.pool, storage, cipher), humaninput.New(h.pool, storage, cipher))...)
			if err != nil {
				t.Fatal(err)
			}
			store := h.store.WithInputCipher(cipher)
			scheduler := h.scheduler(t, h.transactions, registry)
			step := func(want bool) {
				t.Helper()
				worked, err := scheduler.RunOnce(ctx)
				if err != nil || worked != want {
					t.Fatalf("step %t want %t: %v", worked, want, err)
				}
			}
			read := func() runstore.WorkflowRun {
				r, err := store.GetRun(ctx, "operation-run")
				if err != nil {
					t.Fatal(err)
				}
				return r
			}
			step(true)
			run := read()
			if mode == "missing-key" {
				if run.AwaitingInput || run.State != runstore.RunFailed {
					t.Fatal("missing key did not fail", run.State)
				}
				return
			}
			if run.State != runstore.RunRunning || !run.AwaitingInput || run.SchedulerClaim != nil {
				stages, _ := store.ListStageExecutions(ctx, run.RunID)
				t.Fatalf("not parked %s %v %+v", run.State, run.StateReason, stages[0].Termination)
			}
			step(false)
			pending, err := store.PendingInput(ctx, run.OwnerID, run.RunID)
			if err != nil || pending.Question != "Which report format?" || len(pending.Options) != 3 {
				t.Fatal("missing question", err)
			}
			if _, err := store.PendingInput(ctx, "foreign", run.RunID); !errors.Is(err, runstore.ErrNotFound) {
				t.Fatal("foreign read", err)
			}
			if err := h.store.VerifyInputKey(ctx); !errors.Is(err, runstore.ErrInputUnavailable) {
				t.Fatal("unprotected restore", err)
			}
			if err := store.VerifyInputKey(ctx); err != nil {
				t.Fatal(err)
			}
			scheduler = h.scheduler(t, h.transactions, registry)
			reply := runstore.InputReply{RequestID: pending.RequestID, Choice: "both"}
			if _, err = store.AnswerHumanInput(ctx, "foreign", run.RunID, "key", reply); !errors.Is(err, runstore.ErrNotFound) {
				t.Fatal("foreign answer", err)
			}
			if mode == "cancel" || mode == "expired" {
				if mode == "cancel" {
					_, err = store.RequestRunCancellation(ctx, run.RunID, runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: time.Now()})
				} else {
					_, err = h.pool.Exec(ctx, `UPDATE workflow_runs SET input_expires_at=clock_timestamp()-interval '1 second' WHERE run_id=$1`, run.RunID)
				}
				if err != nil {
					t.Fatal(err)
				}
				step(true)
				if _, err := store.AnswerHumanInput(ctx, run.OwnerID, run.RunID, "key", reply); !errors.Is(err, runstore.ErrConflict) {
					t.Fatal("closed question", err)
				}
				if got := read(); got.AwaitingInput || (mode == "cancel" && got.State != runstore.RunCancelled) || (mode == "expired" && got.State != runstore.RunFailed) {
					t.Fatal(got.State)
				}
				step(false)
				return
			}
			control, err := store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: run.OwnerID, Paused: true})
			if err != nil {
				t.Fatal(err)
			}
			if mode == "race" {
				result := make(chan error, 2)
				for _, v := range []string{"json", "markdown"} {
					go func() {
						_, e := store.AnswerHumanInput(ctx, run.OwnerID, run.RunID, v, runstore.InputReply{RequestID: pending.RequestID, Choice: v})
						result <- e
					}()
				}
				a, b := <-result, <-result
				if a == nil {
					a, b = b, a
				}
				if b != nil || !errors.Is(a, runstore.ErrConflict) {
					t.Fatal("not one winner", a, b)
				}
				return
			}
			reply.Choice = mode
			accepted, err := store.AnswerHumanInput(ctx, run.OwnerID, run.RunID, "key", reply)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = store.AnswerHumanInput(ctx, run.OwnerID, run.RunID, "other", reply); !errors.Is(err, runstore.ErrConflict) {
				t.Fatal("lost race", err)
			}
			step(false)
			if got := read(); got.AwaitingInput || got.InputActiveUntil != nil {
				t.Fatal("paused admission spent time")
			}
			if _, err := store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: run.OwnerID, ExpectedRevision: control.Revision}); err != nil {
				t.Fatal(err)
			}
			// Simulate process loss on the first post-answer claim. The active
			// deadline is fixed across subsequent claims, even on another lane.
			first, err := store.ClaimRunnableRun(ctx, "lost-claim", time.Minute, nil, resolved.LaneClassTool)
			if err != nil || first.InputActiveUntil == nil {
				t.Fatal("missing active budget", err)
			}
			if err := store.ReleaseRunClaim(ctx, run.RunID, "lost-claim"); err != nil {
				t.Fatal(err)
			}
			for range 4 {
				if worked, err := scheduler.RunOnce(ctx); err != nil {
					t.Fatal(err)
				} else if !worked {
					break
				}
			}
			stages, err := store.ListStageExecutions(ctx, run.RunID)
			if err != nil || len(stages) != 2 || read().State != runstore.RunSucceeded {
				for _, stage := range stages {
					t.Logf("%s %s %+v", stage.StageName, stage.State, stage.Termination)
				}
				t.Fatal("progress", read().State, err)
			}
			for _, stage := range stages {
				if stage.StageName == "compare" {
					_, json := stage.AcceptedResult.Artifacts["diff"]
					_, markdown := stage.AcceptedResult.Artifacts["report"]
					if json != (mode != "markdown") || markdown != (mode != "json") {
						t.Fatal("wrong output formats")
					}
				}
			}
			replay, err := store.AnswerHumanInput(ctx, run.OwnerID, run.RunID, "key", reply)
			if err != nil || !replay.Replayed || accepted.Replayed || replay.RequestID != accepted.RequestID || !replay.AcceptedAt.Equal(accepted.AcceptedAt) {
				t.Fatal("replay", err)
			}
			step(false)
			if !first.InputActiveUntil.Equal(*read().InputActiveUntil) {
				t.Fatal("recovery renewed the active allowance")
			}
			var encrypted, receipt []byte
			if err = h.pool.QueryRow(ctx, `SELECT r.input_body,m.response FROM workflow_runs r JOIN mutation_receipts m ON r.run_id=m.run_id WHERE r.run_id=$1`, run.RunID).Scan(&encrypted, &receipt); err != nil {
				t.Fatal(err)
			}
			for _, b := range [][]byte{encrypted, receipt} {
				if bytes.Contains(b, []byte(pending.Question)) || bytes.Contains(b, []byte(mode)) {
					t.Fatal("clear decision")
				}
			}
			if err := rundeletion.New(h.pool, storage).DeleteReleasedTerminalRun(ctx, run.OwnerID, run.RunID); err != nil {
				t.Fatal(err)
			}
			var remains bool
			if err = h.pool.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM mutation_receipts WHERE run_id=$1)`, run.RunID).Scan(&remains); err != nil || remains {
				t.Fatal("orphaned receipt", err)
			}
		})
	}
}
