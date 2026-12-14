package scheduler

import (
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/rundeletion"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestPostgresWorkflowCall(t *testing.T) {
	for _, test := range []struct {
		name, data, chosen string
		count              int
		state              runstore.WorkflowRunState
	}{
		{"first", `{"kind":"go","action":"first","order":22}`, "c1_read", 9, runstore.RunSucceeded},
		{"second", `{"kind":"go","action":"second","order":11}`, "c2_copy", 9, runstore.RunSucceeded},
		{"stop", `{"kind":"stop"}`, "", 2, runstore.RunSucceeded},
		{"unexpected", `{"kind":"go","action":"order-read@1"}`, "", 1, runstore.RunFailed},
		{"ambiguous", `{"kind":"go","action":"first","act\u0069on":"second"}`, "", 1, runstore.RunFailed},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newSelectionHarness(t, test.data, "bounded-call@1", []string{"workflow-call/caller.yaml", "workflow-call/order-read.yaml", "workflow-call/order-copy.yaml"})
			ctx := t.Context()
			var persistence AtomicPersistence = h.transactions
			fault := &repeatProgressionFault{PostgresPersistence: h.transactions, mode: "after"}
			if test.chosen != "" {
				persistence = fault
			}
			s := h.scheduler(t, persistence, h.registry)
			_, err := s.RunOnce(ctx)
			if test.chosen != "" {
				if !errors.Is(err, errStagePilotLostAcknowledgement) || !fault.done {
					t.Fatalf("missing transition fault: %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
			// A new Scheduler resumes from the committed transition alone.
			s = h.scheduler(t, h.transactions, h.registry)
			for range test.count + 2 {
				if _, err := s.RunOnce(ctx); err != nil {
					t.Fatal(err)
				}
			}
			run, err := h.store.GetRun(ctx, "operation-run")
			if err != nil || run.State != test.state {
				t.Fatalf("Run state %s, error %v", run.State, err)
			}
			stages, err := h.store.ListStageExecutions(ctx, run.RunID)
			if err != nil || len(stages) != test.count {
				t.Fatalf("executions %d, error %v", len(stages), err)
			}
			hits := 0
			for _, st := range stages {
				if b := st.StageContext.TokenBudget; b == nil || b.Version != 1 || b.Available != 0 || b.Spent != "0" {
					t.Fatalf("unbudgeted operation %s: %+v", st.StageName, b)
				}
				if st.Attempt != 1 {
					t.Fatal("replayed Stage")
				}
				if strings.Contains(st.StageName, "_execute_") && !strings.HasSuffix(st.StageName, "_join") {
					if test.chosen == "" || !strings.HasSuffix(st.StageName, test.chosen) {
						t.Fatalf("unexpected branch %q", st.StageName)
					}
					hits++
				}
			}
			if test.chosen != "" && hits != 2 {
				t.Fatalf("branch hits %d", hits)
			}
			if test.state == runstore.RunSucceeded {
				scope, _ := h.artifacts.Run(run.RunID)
				output, err := scope.Read(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"})
				if err != nil || string(output.Payload.Data) != test.data {
					t.Fatalf("exact output mismatch %v", err)
				}
			}
		})
	}
}

func TestPostgresWorkflowCallCancelledAfterChoice(t *testing.T) {
	ctx := t.Context()
	h := newSelectionHarness(t, `{"kind":"go","action":"first"}`, "bounded-call@1", []string{"workflow-call/caller.yaml", "workflow-call/order-read.yaml", "workflow-call/order-copy.yaml"})
	fault := &repeatProgressionFault{PostgresPersistence: h.transactions, mode: "after"}
	_, err := h.scheduler(t, fault, h.registry).RunOnce(ctx)
	if !errors.Is(err, errStagePilotLostAcknowledgement) {
		t.Fatalf("expected a committed choice: %v", err)
	}
	if _, err = h.store.RequestRunCancellation(ctx, "operation-run", runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	s := h.scheduler(t, h.transactions, h.registry)
	for range 4 {
		if _, err = s.RunOnce(ctx); err != nil {
			t.Fatal(err)
		}
	}
	run, err := h.store.GetRun(ctx, "operation-run")
	if err != nil || run.State != runstore.RunCancelled {
		t.Fatalf("state=%s: %v", run.State, err)
	}
	stages, err := h.store.ListStageExecutions(ctx, run.RunID)
	if err != nil || len(stages) != 2 {
		t.Fatalf("stages=%d: %v", len(stages), err)
	}
	for _, st := range stages {
		if st.StageName != "r1_check" && (st.State != runstore.StageCancelled || st.AdmittedAt != nil) {
			t.Fatalf("late dispatch: %s %s", st.StageName, st.State)
		}
	}
	if err = rundeletion.New(h.pool, artifactpgtest.NewStorage()).DeleteReleasedTerminalRun(ctx, run.OwnerID, run.RunID); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err = h.store.ReadLLMCost(ctx, run.OwnerID, run.RunID); !errors.Is(err, runstore.ErrNotFound) {
		t.Fatalf("retained deleted balance: %v", err)
	}
}
