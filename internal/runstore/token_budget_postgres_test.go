package runstore

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

var tokenReceiptTime = time.Unix(100, 0).UTC()

func budgetFixture(t *testing.T, limit, reserve int64) *pgxpool.Pool {
	t.Helper()
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	store := NewPostgresStore(pool, nil)
	params := testRunParams("budget")
	params.MaxTotalTokens, params.VerificationReserve = &limit, reserve
	if _, err := createRun(ctx, store, params); err != nil {
		t.Fatal(err)
	}
	if _, err := admitTestRun(ctx, store, "budget"); err != nil {
		t.Fatal(err)
	}
	if _, err := store.CreateStageExecution(ctx, testActiveStageParams("budget", "attempt", "turn")); err != nil {
		t.Fatal(err)
	}
	if err := store.RecordStageAllocation(ctx, testStageAllocation("attempt", "worker")); err != nil {
		t.Fatal(err)
	}
	return pool
}

func tokenHold(allocation string, amount int64, verify bool) LLMCostReport {
	return LLMCostReport{StageExecutionID: "attempt", AllocationID: allocation, ReserveTokens: &amount, Verification: verify,
		Contribution: reporting.CostContribution{ReceivedAt: tokenReceiptTime}}
}

func tokenSettlement(allocation, id string, total int64, final bool) LLMCostReport {
	input, output := total/2, total/4 // The provider total can exceed the sum of components.
	return LLMCostReport{StageExecutionID: "attempt", AllocationID: allocation,
		Contribution: reporting.CostContribution{ReceivedAt: tokenReceiptTime, ReportID: id, Complete: final, ModelCalls: 1,
			Usage: &reporting.TokenContribution{Groups: []reporting.TokenObservation{
				{Model: "primary", Input: &input, Output: &output, Total: &total},
			}}}}
}

func postTokens(ctx context.Context, pool *pgxpool.Pool, report LLMCostReport) (bool, error) {
	var changed bool
	err := pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error {
		v, err := NewPostgresStore(tx, nil).ApplyLLMCostReport(ctx, report)
		changed = v.Changed
		return err
	})
	return changed && err == nil, err
}

func requireTokenPost(t *testing.T, pool *pgxpool.Pool, report LLMCostReport, wantChange bool, wantErr error) {
	t.Helper()
	changed, err := postTokens(t.Context(), pool, report)
	if changed != wantChange || !errors.Is(err, wantErr) {
		t.Fatalf("changed=%t err=%v, want %t %v", changed, err, wantChange, wantErr)
	}
}

func requireRunBalance(t *testing.T, pool *pgxpool.Pool, wantHeld, wantLeft, wantFree int64) {
	t.Helper()
	var raw []byte
	if err := pool.QueryRow(t.Context(), "SELECT token_budget FROM workflow_runs WHERE run_id='budget'").Scan(&raw); err != nil {
		t.Fatal(err)
	}
	var b runTokenBudget
	if err := strictjson.DecodeNonNull(raw, &b); err != nil {
		t.Fatal(err)
	}
	totals, _, _, err := NewPostgresStore(pool, nil).ReadLLMCost(t.Context(), "user-1", "budget")
	if err != nil {
		t.Fatal(err)
	}
	left, err := b.available(totals.LLMCostTotals, true)
	if err != nil {
		t.Fatal(err)
	}
	free, err := b.available(totals.LLMCostTotals, false)
	if v := totals.TokenBudget; v == nil || v.Held != wantHeld || v.Available != wantLeft || v.AvailableForGeneration != wantFree || v.Version != 1 {
		t.Fatalf("projected balance: %+v", v)
	}
	if err != nil || b.Held != wantHeld || left != wantLeft || free != wantFree {
		t.Fatalf("budget=%+v left=%d free=%d err=%v, want held=%d left=%d free=%d", b, left, free, err, wantHeld, wantLeft, wantFree)
	}
}

func TestPostgresRunTokenBudgetConcurrentSettlement(t *testing.T) {
	ctx := t.Context()
	pool := budgetFixture(t, 22000, 0)
	initial := tokenHold("", 8000, false)
	// Keep the Run lock while a second connection attempts to reserve the
	// same capacity. The loser must see the committed hold before admission.
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if _, err := NewPostgresStore(tx, nil).ApplyLLMCostReport(ctx, initial); err != nil {
		t.Fatal(err)
	}
	other, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer other.Rollback(ctx)
	started := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		close(started)
		_, err := NewPostgresStore(other, nil).ApplyLLMCostReport(ctx, tokenHold("worker", 15000, false))
		done <- err
	}()
	<-started
	commitErr := tx.Commit(ctx)
	err = <-done
	if commitErr != nil || !errors.Is(err, ErrConflict) {
		t.Fatalf("commit=%v conflict=%v", commitErr, err)
	}
	if err = other.Rollback(ctx); err != nil {
		t.Fatal(err)
	}
	requireRunBalance(t, pool, 8000, 14000, 14000)
	requireTokenPost(t, pool, initial, false, nil)
	requireTokenPost(t, pool, tokenHold("", 7999, false), false, ErrConflict)
	requireTokenPost(t, pool, tokenHold("", 8000, true), false, ErrConflict)
	final := tokenSettlement("", "final", 5400, true)
	requireTokenPost(t, pool, final, true, nil)
	// Reopen on a fresh PostgreSQL connection after a lost commit reply.
	pool.Reset()
	requireRunBalance(t, pool, 0, 16600, 16600)
	requireTokenPost(t, pool, final, false, nil)
	requireTokenPost(t, pool, tokenSettlement("", "final", 5500, true), false, ErrConflict)
	requireTokenPost(t, pool, initial, false, nil)
	requireRunBalance(t, pool, 0, 16600, 16600)
	requireTokenPost(t, pool, tokenHold("worker", 16601, false), false, ErrConflict)
	requireTokenPost(t, pool, tokenHold("worker", 16600, false), true, nil)
	requireRunBalance(t, pool, 16600, 0, 0)
}

func TestPostgresRunTokenBudgetCoverage(t *testing.T) {
	pool := budgetFixture(t, 22000, 6000)
	requireTokenPost(t, pool, tokenHold("", 20000, false), false, ErrConflict)
	requireTokenPost(t, pool, tokenHold("", 8000, true), true, nil)
	requireTokenPost(t, pool, tokenSettlement("", "partial", 3000, false), true, nil)
	requireRunBalance(t, pool, 5000, 0, 0)
	requireTokenPost(t, pool, tokenHold("worker", 1, true), false, ErrConflict)
	requireTokenPost(t, pool, tokenSettlement("", "complete", 5400, true), true, nil)
	requireRunBalance(t, pool, 0, 16600, 10600)
	requireTokenPost(t, pool, tokenHold("worker", 10600, false), true, nil)
	requireRunBalance(t, pool, 10600, 6000, 0)
	requireTokenPost(t, pool, tokenSettlement("worker", "over", 11000, true), true, nil)
	requireRunBalance(t, pool, 0, 0, 0)
	totals, _, _, err := NewPostgresStore(pool, nil).ReadLLMCost(t.Context(), "user-1", "budget")
	if err != nil || totals.Usage == nil || totals.Usage.Groups["model:primary"].Total.Value != "16400" {
		t.Fatalf("overrun debit was lost: %+v %v", totals.Usage, err)
	}
}

func TestPostgresRunTokenBudgetCancellation(t *testing.T) {
	pool := budgetFixture(t, 22000, 0)
	requireTokenPost(t, pool, tokenHold("worker", 8000, false), true, nil)
	_, err := NewPostgresStore(pool, nil).RequestRunCancellation(t.Context(), "budget", WorkflowRunCancellation{Code: CancellationUserRequested, RequestedAt: time.Now()})
	if err != nil {
		t.Fatal(err)
	}
	requireTokenPost(t, pool, tokenHold("", 1, false), false, ErrInvalid)
	unknown := tokenSettlement("worker", "unknown", 0, true)
	unknown.Contribution.Usage = nil
	requireTokenPost(t, pool, unknown, true, nil)
	requireRunBalance(t, pool, 8000, 0, 0)
}

func TestRunTokenBudgetBounds(t *testing.T) {
	for _, c := range []struct{ limit, reserve int64 }{
		{-1, 0}, {exactinteger.Max + 1, 0}, {50, -1}, {50, 51},
	} {
		if _, err := (CreateRunParams{MaxTotalTokens: &c.limit, VerificationReserve: c.reserve}).initialTokenBudget(); !errors.Is(err, ErrInvalid) {
			t.Errorf("%+v: %v", c, err)
		}
	}
	pool := budgetFixture(t, 0, 0)
	requireTokenPost(t, pool, tokenHold("", -1, false), false, ErrInvalid)
	requireTokenPost(t, pool, tokenHold("", 1, true), false, ErrConflict)
	requireTokenPost(t, pool, tokenHold("", 0, false), true, nil)
	requireRunBalance(t, pool, 0, 0, 0)
}

func TestPostgresRunTokenBudgetDirectAndSummary(t *testing.T) {
	pool := budgetFixture(t, 22000, 0)
	requireTokenPost(t, pool, tokenHold("", 1000, false), true, nil)
	requireTokenPost(t, pool, tokenHold("worker", 8000, false), true, nil)
	requireTokenPost(t, pool, tokenSettlement("", "planner", 300, true), true, nil)

	phase := reporting.WorkerModelUsage{ModelCalls: 1, InputTokens: 900, OutputTokens: 100, TotalTokens: 1100}
	calls, input, output, total := int64(3), int64(2700), int64(300), int64(3300)
	m := reporting.ExecutionMetrics{
		Tools: map[string]reporting.ToolMetrics{}, ModelCalls: &calls, InputTokens: &input, OutputTokens: &output, TotalTokens: &total,
		ModelPhases: &reporting.WorkerModelPhases{Main: phase, Compaction: phase, Finalization: phase, Summarization: phase},
		PhaseModels: map[string]string{"main": "primary", "compaction": "auxiliary", "finalization": "primary", "summarization": "auxiliary"},
		Summarizer:  &reporting.WorkerSummarizerMetrics{Attempts: 1, Succeeded: 1, ModelCalls: 1, InputTokens: 900, OutputTokens: 100, TotalTokens: 1100, FailureCodes: map[string]uint64{}},
	}
	if err := m.Validate(); err != nil {
		t.Fatal(err)
	}
	report := LLMCostReport{StageExecutionID: "attempt", AllocationID: "worker", Contribution: reporting.CostContribution{
		ReportID: "phases", Complete: true, ReceivedAt: tokenReceiptTime, ModelCalls: m.LogicalModelCalls(), Usage: m.TokenContribution(),
	}}
	requireTokenPost(t, pool, report, true, nil)
	requireTokenPost(t, pool, report, false, nil)
	// 22,000 - 300 Planner - 3,300 direct - 1,100 terminal summary.
	requireRunBalance(t, pool, 0, 17300, 17300)
}
