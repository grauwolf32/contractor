package telemetry_test

import (
	"errors"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/rundeletion"
	"github.com/grauwolf32/contractor/internal/runservice"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/grauwolf32/contractor/internal/telemetry"
)

func TestPostgresCostFieldsKeepExactProjectSpendThroughReplayRetentionAndDeletion(t *testing.T) {
	ctx := t.Context()
	pool := isolatedTelemetryPool(t, ctx)
	projects := projectstore.NewPostgresStore(pool)
	project, _, err := projects.Create(ctx, projectstore.CreateParams{ProjectID: "cost-project", OwnerID: "user", Kind: projectstore.KindProject, Name: "Cost", IdempotencyKey: "create-cost", RequestDigest: "sha256:" + strings.Repeat("a", 64)})
	if err != nil {
		t.Fatal(err)
	}
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	_, err = runstoretest.CreateRun(ctx, store, runstore.CreateRunParams{RunID: "run-telemetry", OwnerID: "user", ProjectID: &project.ProjectID, LaneClass: resolved.LaneClassModel, WorkflowName: "workflow", WorkflowVersion: "1", WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: []byte(`{"name":"workflow"}`), Parameters: map[string]string{}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err = store.TransitionRun(ctx, "run-telemetry", runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"}); err != nil {
		t.Fatal(err)
	}
	if _, err = store.TransitionRun(ctx, "run-telemetry", runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"}); err != nil {
		t.Fatal(err)
	}
	stage := createTelemetryStage(t, ctx, store, "stage-cost", "allocation-cost", "session-cost")
	reports := runservice.NewCostReports(pool)
	when := time.Date(2026, 10, 1, 0, 0, 0, 0, time.UTC)
	e := allocationEnvelope(stage, "allocation-cost", when, true)
	setUsage := func(m *reporting.ExecutionMetrics, n, cached int64) {
		zero := int64(0)
		m.InputTokens, m.OutputTokens, m.TotalTokens = &n, &zero, &n
		m.ModelPhases = &reporting.WorkerModelPhases{Main: reporting.WorkerModelUsage{ModelCalls: uint64(*m.ModelCalls), InputTokens: uint64(n), TotalTokens: uint64(n)}}
		if cached > 0 {
			m.PromptCache = map[string]reporting.PromptCacheHits{"main": {Hits: 1, CachedInputTokens: uint64(cached)}}
		}
	}
	setUsage(&e.Report.Worker.Metrics, 100, 80)
	e.Report.Worker.Metrics.LLMCost = &reporting.LLMCost{Currency: "USD", Calls: 3, Groups: []reporting.LLMCostGroup{{Model: "worker-model", Phase: "main", Source: "provider", Calls: 3, Amount: "0.1"}}}
	// A parent write failure must roll back the diagnostic receipt, participant
	// snapshot and Run subtotal together, so retry remains safe.
	if _, err := pool.Exec(ctx, `UPDATE projects SET llm_cost='{"currency":"EUR"}'::jsonb WHERE project_id=$1`, project.ProjectID); err != nil {
		t.Fatal(err)
	}
	if err := reports.RecordAllocationReport(ctx, e); err == nil {
		t.Fatal("invalid parent cost committed a report")
	}
	assertTelemetryCount(t, ctx, pool, "allocation_execution_reports", stage, 0)
	if _, err := pool.Exec(ctx, `UPDATE projects SET llm_cost=$2::jsonb WHERE project_id=$1`, project.ProjectID, "{}"); err != nil {
		t.Fatal(err)
	}
	partial := allocationEnvelope(stage, "allocation-cost", when.Add(-time.Minute), false)
	partial.Report.ReportID = "allocation-partial-cost"
	partial.Report.Worker.ReportID = "worker-partial-cost"
	*partial.Report.Worker.Metrics.ModelCalls = 1
	setUsage(&partial.Report.Worker.Metrics, 50, 40)
	partial.Report.Worker.Metrics.LLMCost = &reporting.LLMCost{Currency: "USD", Calls: 1, Groups: []reporting.LLMCostGroup{{Model: "worker-model", Phase: "main", Source: "provider", Calls: 1, Amount: "0.05"}}}
	if err := reports.RecordAllocationReport(ctx, partial); err != nil {
		t.Fatal(err)
	}
	if v, err := reports.GetLLMCost(ctx, "user", "project", project.ProjectID); err != nil || v.Coverage != "partial" || v.Amount == nil || *v.Amount != "0.05" {
		t.Fatalf("partial: %+v %v", v, err)
	}
	var wg sync.WaitGroup
	failures := make(chan error, 8)
	for range 8 {
		wg.Go(func() { failures <- reports.RecordAllocationReport(ctx, e) })
	}
	wg.Wait()
	close(failures)
	for err := range failures {
		if err != nil {
			t.Fatal(err)
		}
	}
	p := plannerEnvelope(stage, "session-cost", when)
	setUsage(&p.Report.Metrics, 10, 0)
	p.Report.Metrics.LLMCost = &reporting.LLMCost{Currency: "USD", Calls: 2, Groups: []reporting.LLMCostGroup{{Model: "planner-model", Phase: "main", Source: "gateway", Calls: 2, Amount: "0.2"}}}
	if err := reports.RecordPlannerReport(ctx, p); err != nil {
		t.Fatal(err)
	}
	// A recovered Planner completion without new observations ensures a
	// placeholder. It must leave the complete original and its cost intact.
	placeholder := plannerEnvelope(stage, "session-cost", when.Add(time.Minute))
	placeholder.Report.ReportID = "planner-missing-session-cost"
	placeholder.Report.Complete = false
	placeholder.Report.Metrics.ModelCalls = nil
	if err := reports.RecordPlannerReport(ctx, placeholder); err != nil {
		t.Fatal(err)
	}
	assertTelemetryCount(t, ctx, pool, "planner_execution_reports", stage, 1)
	require := func(scope, id string) {
		t.Helper()
		v, err := reports.GetLLMCost(ctx, "user", scope, id)
		if c := v.PromptCache; c == nil || c.Calls != "5" || c.Hits != "1" || c.CachedInputTokens != "80" || c.InputTokens != "110" {
			t.Fatalf("%s after replay or deletion: %+v %v", scope, c, err)
		}
		if err != nil || v.Amount == nil || *v.Amount != "0.3" || v.Calls != "5" || v.Reports != "2" || v.Basis != "mixed" || v.HistoricalGap {
			t.Fatalf("%s cost=%+v: %v", scope, v, err)
		}
	}
	require("run", "run-telemetry")
	require("project", project.ProjectID)
	if _, err := reports.GetLLMCost(ctx, "foreign", "project", project.ProjectID); !errors.Is(err, telemetry.ErrNotFound) {
		t.Fatalf("foreign cost: %v", err)
	}
	finishTelemetryStage(t, ctx, store, stage)
	if _, err := reports.CleanupExpired(ctx, when.Add(60*24*time.Hour), 100); err != nil {
		t.Fatal(err)
	}
	assertTelemetryCount(t, ctx, pool, "allocation_execution_reports", stage, 0)
	require("project", project.ProjectID)
	// A replay after full diagnostics expired still finds its last counted
	// contribution in the existing allocation/Stage record.
	if err := reports.RecordAllocationReport(ctx, e); err != nil {
		t.Fatal(err)
	}
	require("run", "run-telemetry")
	if _, err := store.TransitionRun(ctx, "run-telemetry", runstore.RunRunning, runstore.RunSucceeded, runstore.Reason{Code: "finished"}); err != nil {
		t.Fatal(err)
	}
	if err := store.MarkStageAllocationReleased(ctx, "allocation-cost"); err != nil {
		t.Fatal(err)
	}
	if err := rundeletion.New(pool, artifactpgtest.NewStorage()).DeleteReleasedTerminalRun(ctx, "user", "run-telemetry"); err != nil {
		t.Fatal(err)
	}
	require("project", project.ProjectID)
	if _, err := pool.Exec(ctx, `DELETE FROM projects WHERE project_id=$1`, project.ProjectID); err != nil {
		t.Fatal(err)
	}
	if _, err := reports.GetLLMCost(ctx, "user", "project", project.ProjectID); !errors.Is(err, telemetry.ErrNotFound) {
		t.Fatalf("deleted Project retained cost resource: %v", err)
	}
}

func TestPostgresCostReceiptOrderMatchesDiagnostics(t *testing.T) {
	for _, role := range []string{"worker", "planner"} {
		t.Run(role, func(t *testing.T) {
			ctx := t.Context()
			pool := isolatedTelemetryPool(t, ctx)
			store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
			createTelemetryRun(t, ctx, store)
			stage := createTelemetryStage(t, ctx, store, "stage-cost", "allocation-cost", "session-cost")
			reports := runservice.NewCostReports(pool)
			at := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
			put := func(id string, offset time.Duration, n int64, amount string, complete bool) {
				t.Helper()
				received := at.Add(offset)
				edit := func(r *reporting.ExecutionReport) {
					r.ReportID = role + "-" + id
					r.Metrics.ModelCalls = &n
					r.Metrics.LLMCost = &reporting.LLMCost{Currency: "USD", Calls: n, Groups: []reporting.LLMCostGroup{{Model: "model", Phase: "main", Source: "provider", Calls: n, Amount: amount}}}
				}
				if role == "planner" {
					p := plannerEnvelope(stage, "session-cost", at)
					p.ReceivedAt = received
					p.Report.Complete = complete
					edit(&p.Report)
					if err := reports.RecordPlannerReport(ctx, p); err != nil {
						t.Error(err)
					}
				} else {
					e := allocationEnvelope(stage, "allocation-cost", at, complete)
					e.ReceivedAt = received
					e.Report.ReportID = "allocation-" + id
					// A complete Worker section alone must not block a later report.
					e.Report.Worker.Complete = true
					edit(&e.Report.Worker)
					if err := reports.RecordAllocationReport(ctx, e); err != nil {
						t.Error(err)
					}
				}
			}
			check := func(calls int64, amount, unknown string) {
				t.Helper()
				v, err := reports.GetLLMCost(ctx, "user", "run", "run-telemetry")
				if err != nil || v.Amount == nil || *v.Amount != amount || v.Calls != strconv.FormatInt(calls, 10) || v.UnknownReports != unknown || v.Reports != "1" {
					t.Fatalf("cost %+v: %v", v, err)
				}
				metrics, err := reports.RebuildStageMetrics(ctx, stage, contracts.APIVersion)
				if err != nil || metrics.Summary.ModelCalls != calls {
					t.Fatalf("summary %+v: %v", metrics.Summary, err)
				}
			}
			put("c", time.Second, 1, "0.01", false)
			put("b", 2*time.Second+900*time.Nanosecond, 2, "0.02", false)
			put("c", 3*time.Second, 1, "0.01", false)
			check(2, "0.02", "1")
			// A receipt tied with B at database precision must win by ID,
			// even while the older C is being redelivered.
			var writes sync.WaitGroup
			writes.Go(func() { put("a", 2*time.Second, 3, "0.03", false) })
			writes.Go(func() { put("c", 4*time.Second, 1, "0.01", false) })
			writes.Wait()
			check(3, "0.03", "1")
			finishTelemetryStage(t, ctx, store, stage)
			if _, err := reports.CleanupExpired(ctx, at.Add(60*24*time.Hour), 100); err != nil {
				t.Fatal(err)
			}
			put("b", 61*24*time.Hour, 2, "0.02", false)
			table := "allocation_execution_reports"
			if role == "planner" {
				table = "planner_execution_reports"
			}
			assertTelemetryCount(t, ctx, pool, table, stage, 0)
			v, err := reports.GetLLMCost(ctx, "user", "run", "run-telemetry")
			if err != nil || v.Amount == nil || *v.Amount != "0.03" {
				t.Fatalf("expired replay %+v: %v", v, err)
			}
			put("final", 62*24*time.Hour, 4, "0.04", true)
			check(4, "0.04", "0")
		})
	}
}
