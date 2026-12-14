package scheduler

import (
	"context"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runcost"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
)

func TestPostgresRunTokenBudgetAdmission(t *testing.T) {
	for _, tc := range []struct {
		name           string
		limit, reserve int64
		verification   bool
		wantCalls      int
	}{
		{"zero", 0, 0, false, 0},
		{"generation protected", 22000, 16000, false, 0},
		{"exact generation", 22000, 14000, false, 1},
		{"verification", 22000, 16000, true, 1},
		{"exact verification", 8000, 8000, true, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			h := newDeferredPlacementHarness(t, ctx, nil, func(w *resolved.ResolvedWorkflow) {
				w.TokenBudget = &resolved.TokenBudget{MaxTotalTokens: tc.limit, VerificationReserve: tc.reserve}
				s := w.Stages["copy"]
				s.TokenGrant = &resolved.TokenGrant{Agents: map[string]int64{"builder": 8000}, Verification: tc.verification}
				w.Stages["copy"] = s
			})
			// Include the pre-admission cost slot written by actual placement.
			participants := runcost.NewParticipants(h.pool, artifactpgtest.NewStorage())
			h.workers.allocator.pin = func(ctx context.Context, rs []controlplane.Reservation) error {
				return pgx.BeginFunc(ctx, h.pool, func(tx pgx.Tx) error {
					for _, r := range rs {
						if err := participants.RecordStageAllocation(ctx, tx, stageAllocationFromReservation(r)); err != nil {
							return err
						}
					}
					return nil
				})
			}
			if tc.name == "zero" {
				if _, err := h.pool.Exec(ctx, "UPDATE workflow_runs SET state='pending',started_at=NULL WHERE run_id='run-1'"); err != nil {
					t.Fatal(err)
				}
			}
			if worked, err := h.scheduler.RunOnce(ctx); !worked || err != nil {
				t.Fatalf("scheduler worked=%v: %v", worked, err)
			}
			run, err := h.store.GetRun(ctx, "run-1")
			if err != nil {
				t.Fatal(err)
			}
			c, _, _, err := h.store.ReadLLMCost(ctx, "user-1", "run-1")
			if err != nil || c.TokenBudget == nil {
				t.Fatalf("missing balance: %v", err)
			}
			b := c.TokenBudget
			if h.invoker.calls != tc.wantCalls || b.Held != int64(tc.wantCalls*8000) || b.Spent != "0" || b.Available != tc.limit-b.Held || b.AvailableForGeneration != max(0, b.Available-tc.reserve) {
				t.Fatalf("calls=%d state=%s balance=%+v", h.invoker.calls, run.State, b)
			}
			if tc.wantCalls == 0 {
				if h.workers.prepareCalls != 0 || run.State != runstore.RunFailed {
					t.Fatalf("prepares=%d state=%s", h.workers.prepareCalls, run.State)
				}
			} else if run.State != runstore.RunSucceeded {
				t.Fatalf("state=%s", run.State)
			} else {
				steps, err := h.store.ListStageExecutions(ctx, run.RunID)
				if err != nil || len(steps) != 1 {
					t.Fatalf("steps=%d: %v", len(steps), err)
				}
				allocations, err := h.store.ListStageAllocations(ctx, steps[0].StageExecutionID)
				if err != nil || len(allocations) != 1 {
					t.Fatalf("allocations=%d: %v", len(allocations), err)
				}
				input, output, spent := int64(2000), int64(1000), int64(5400)
				report := runstore.LLMCostReport{StageExecutionID: steps[0].StageExecutionID, AllocationID: allocations[0].AllocationID, Contribution: reporting.CostContribution{ReceivedAt: time.Now().UTC(), ReportID: "test-receipt", Complete: true, ModelCalls: 1, Usage: &reporting.TokenContribution{Groups: []reporting.TokenObservation{{Model: "primary", Input: &input, Output: &output, Total: &spent}}}}}
				for range 2 {
					if err := pgx.BeginFunc(ctx, h.pool, func(tx pgx.Tx) error { return runcost.ApplyReport(ctx, tx, report) }); err != nil {
						t.Fatal(err)
					}
					cost, _, _, err := h.store.ReadLLMCost(ctx, run.OwnerID, run.RunID)
					if err != nil || cost.TokenBudget == nil || cost.TokenBudget.Held != 0 || cost.TokenBudget.Available != tc.limit-spent || cost.TokenBudget.Spent != "5400" || cost.TokenBudget.Validate() != nil {
						t.Fatalf("settled balance=%+v: %v", cost.TokenBudget, err)
					}
				}
			}
		})
	}
}
