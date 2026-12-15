package runstore

import (
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

var tokenReceiptTime = time.Unix(100, 0).UTC()

func budgetFixture(t *testing.T, limit, reserve, planner, worker int64, verification bool) *pgxpool.Pool {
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
	catalog, _, err := configload.LoadUnionReadOnly("../../testdata/configs", filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := catalog.Workflow("artifact-copy@1")
	if err != nil {
		t.Fatal(err)
	}
	stage := workflow.Stages[workflow.EntryStage]
	if planner > 0 {
		stage.Planner = resolved.PlannerRef{PlannerID: "streamline", Version: "1"}
	}
	stage.TokenGrant = &resolved.TokenGrant{Planner: planner, Agents: map[string]int64{"builder": worker}, Verification: verification}
	attempt := testActiveStageParams("budget", "attempt", workflow.EntryStage)
	attempt.StageSpecSnapshot, err = json.Marshal(stage)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.CreateStageExecution(ctx, attempt); err != nil {
		t.Fatal(err)
	}
	if err := store.RecordStageAllocation(ctx, testStageAllocation("attempt", "worker")); err != nil {
		t.Fatal(err)
	}
	requireTokenPost(t, pool, expectedTokenReport("worker"), true, nil)
	return pool
}

func expectedTokenReport(allocation string) LLMCostReport {
	return LLMCostReport{StageExecutionID: "attempt", AllocationID: allocation,
		Contribution: reporting.CostContribution{ReceivedAt: tokenReceiptTime}}
}

// Match Scheduler's Run/Stage lock order, admission and durable replay fence.
func admitBudgetStage(ctx context.Context, tx pgx.Tx) error {
	store := NewPostgresTxStore(tx, nil)
	if _, err := store.LockRunState(ctx, "budget", RunRunning); err != nil {
		return err
	}
	if _, err := store.LockStageState(ctx, "budget", "attempt", StagePreparing); err != nil {
		return err
	}
	if err := store.ReserveStageTokens(ctx, "budget", "attempt"); err != nil {
		return err
	}
	_, err := store.MarkStageAdmitted(ctx, "attempt")
	return err
}

func requireBudgetAdmission(t *testing.T, pool *pgxpool.Pool, want error) {
	t.Helper()
	ctx := t.Context()
	err := pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error { return admitBudgetStage(ctx, tx) })
	if !errors.Is(err, want) {
		t.Fatalf("admission: %v, want %v", err, want)
	}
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
	pool := budgetFixture(t, 22000, 0, 0, 8000, false)
	requireTokenPost(t, pool, expectedTokenReport(""), false, ErrInvalid)
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if err := admitBudgetStage(ctx, tx); err != nil {
		t.Fatal(err)
	}
	// A second claimant sees admitted_at after the first transaction commits.
	other, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer other.Rollback(ctx)
	started := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		close(started)
		done <- admitBudgetStage(ctx, other)
	}()
	<-started
	commitErr := tx.Commit(ctx)
	err = <-done
	if commitErr != nil || err != nil {
		t.Fatalf("commit=%v replay=%v", commitErr, err)
	}
	if err := other.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	requireRunBalance(t, pool, 8000, 14000, 14000)
	requireTokenPost(t, pool, expectedTokenReport("worker"), false, nil)
	// A model-free Planner registers and settles against its zero share.
	requireTokenPost(t, pool, expectedTokenReport(""), true, nil)
	zero := expectedTokenReport("")
	zero.Contribution.ReportID, zero.Contribution.Complete = "zero", true
	requireTokenPost(t, pool, zero, true, nil)
	requireRunBalance(t, pool, 8000, 14000, 14000)
	final := tokenSettlement("worker", "final", 5400, true)
	// Concurrent receipt delivery must settle this reservation exactly once.
	type delivery struct {
		changed bool
		err     error
	}
	deliveries := make(chan delivery, 2)
	for range 2 {
		go func() {
			changed, err := postTokens(ctx, pool, final)
			deliveries <- delivery{changed, err}
		}()
	}
	first, second := <-deliveries, <-deliveries
	if first.err != nil || second.err != nil || first.changed == second.changed {
		t.Fatalf("concurrent delivery: %+v, %+v", first, second)
	}
	// Reopen on a fresh PostgreSQL connection after a lost commit reply.
	pool.Reset()
	requireRunBalance(t, pool, 0, 16600, 16600)
	requireTokenPost(t, pool, final, false, nil)
	requireTokenPost(t, pool, tokenSettlement("worker", "final", 5500, true), false, ErrConflict)
	requireTokenPost(t, pool, expectedTokenReport("worker"), false, nil)
	requireBudgetAdmission(t, pool, nil)
	requireRunBalance(t, pool, 0, 16600, 16600)
}

func TestPostgresRunTokenBudgetCoverage(t *testing.T) {
	blocked := budgetFixture(t, 22000, 6000, 8000, 10600, false)
	requireBudgetAdmission(t, blocked, ErrRunTokenLimit)
	requireRunBalance(t, blocked, 0, 22000, 16000)

	pool := budgetFixture(t, 22000, 6000, 8000, 10600, true)
	requireBudgetAdmission(t, pool, nil)
	requireTokenPost(t, pool, expectedTokenReport(""), true, nil)
	requireRunBalance(t, pool, 18600, 3400, 0)
	requireTokenPost(t, pool, tokenSettlement("", "partial", 3000, false), true, nil)
	requireRunBalance(t, pool, 15600, 0, 0)
	requireTokenPost(t, pool, tokenSettlement("", "complete", 5400, true), true, nil)
	requireRunBalance(t, pool, 10600, 6000, 0)
	requireTokenPost(t, pool, tokenSettlement("worker", "over", 11000, true), true, nil)
	requireRunBalance(t, pool, 0, 0, 0)
	totals, _, _, err := NewPostgresStore(pool, nil).ReadLLMCost(t.Context(), "user-1", "budget")
	if err != nil || totals.Usage == nil || totals.Usage.Groups["model:primary"].Total.Value != "16400" {
		t.Fatalf("overrun debit was lost: %+v %v", totals.Usage, err)
	}
}

func TestPostgresRunTokenBudgetCancellation(t *testing.T) {
	pool := budgetFixture(t, 22000, 0, 0, 8000, false)
	requireBudgetAdmission(t, pool, nil)
	_, err := NewPostgresStore(pool, nil).RequestRunCancellation(t.Context(), "budget", WorkflowRunCancellation{Code: CancellationUserRequested, RequestedAt: time.Now()})
	if err != nil {
		t.Fatal(err)
	}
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
	pool := budgetFixture(t, 0, 0, 0, 1, true)
	requireBudgetAdmission(t, pool, ErrRunTokenLimit)
	requireRunBalance(t, pool, 0, 0, 0)
}

func TestPostgresRunTokenBudgetDirectAndSummary(t *testing.T) {
	pool := budgetFixture(t, 22000, 0, 1000, 8000, false)
	requireBudgetAdmission(t, pool, nil)
	requireTokenPost(t, pool, expectedTokenReport(""), true, nil)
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

func TestPostgresRunTokenBudgetRefusedWorkerReports(t *testing.T) {
	pool := budgetFixture(t, 500, 300, 0, 300, false)
	requireBudgetAdmission(t, pool, ErrRunTokenLimit)
	requireRunBalance(t, pool, 0, 500, 200)
	report := tokenSettlement("worker", "late", 1, true)
	requireTokenPost(t, pool, report, true, nil)
	requireTokenPost(t, pool, report, false, nil)
	requireRunBalance(t, pool, 0, 0, 0)
	totals, _, _, err := NewPostgresStore(pool, nil).ReadLLMCost(t.Context(), "user-1", "budget")
	if err != nil || totals.TokenBudget == nil || !totals.TokenBudget.Overrun || totals.TokenBudget.Spent != "1" {
		t.Fatalf("unexpected pre-admission usage: %+v %v", totals.TokenBudget, err)
	}
}

func TestPostgresRunTokenBudgetIgnoresModelAttribution(t *testing.T) {
	for _, models := range []map[string]string{nil, {"main": "x"}} {
		pool := budgetFixture(t, 22000, 0, 0, 8000, false)
		requireBudgetAdmission(t, pool, nil)
		calls, input, output, total := int64(1), int64(900), int64(100), int64(1100)
		m := reporting.ExecutionMetrics{Tools: map[string]reporting.ToolMetrics{}, ModelCalls: &calls, InputTokens: &input, OutputTokens: &output, TotalTokens: &total,
			ModelPhases: &reporting.WorkerModelPhases{Main: reporting.WorkerModelUsage{ModelCalls: 1, InputTokens: 900, OutputTokens: 100, TotalTokens: 1100}}, PhaseModels: models,
			PromptCache: map[string]reporting.PromptCacheHits{"main": {Hits: 1, CachedInputTokens: 800}}}
		if err := m.Validate(); err != nil {
			t.Fatal(err)
		}
		report := tokenSettlement("worker", "full", total, true)
		report.Contribution.Usage = m.TokenContribution()
		requireTokenPost(t, pool, report, true, nil)
		requireTokenPost(t, pool, report, false, nil)
		requireRunBalance(t, pool, 0, 20900, 20900)
	}
}
