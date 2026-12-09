package runservice

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/telemetry"
)

func TestSharedPostgresAuditLLMCostUsesExistingFieldsAndDoesNotAdvanceRevision(t *testing.T) {
	// Select the canonical report before decoding: sibling fixtures deliberately
	// contain malformed fields that strict report readers must continue rejecting.
	var rawFixtures struct {
		Reports []struct {
			Name string
			Cost json.RawMessage
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "v1alpha1", "llm-cost-cases.json"), &rawFixtures); err != nil {
		t.Fatal(err)
	}
	var gateway reporting.LLMCost
	for _, fixture := range rawFixtures.Reports {
		if fixture.Name == "normalized Gateway estimates" {
			if err := json.Unmarshal(fixture.Cost, &gateway); err != nil {
				t.Fatal(err)
			}
		}
	}
	if gateway.Calls != 7 || gateway.Validate() != nil {
		t.Fatal("missing or invalid normalized Gateway cost fixture")
	}
	for _, tc := range []struct {
		name                 string
		cost                 reporting.LLMCost
		amount, calls, basis string
	}{
		{"provider", reporting.LLMCost{Currency: "USD", Calls: 1, Groups: []reporting.LLMCostGroup{{Model: "openrouter/test", Phase: "main", Source: "provider", Calls: 1, Amount: "0.00000625"}}}, "0.00000625", "1", "reported"},
		{"normalized Gateway phases", gateway, "0.0012431", "7", "estimated"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newCommonTaskRunFixture(t, false)
			ctx := t.Context()
			created, err := f.service.CreateAudit(ctx, f.params)
			if err != nil {
				t.Fatal(err)
			}
			runs := runstore.NewPostgresStore(f.pool, artifactpgtest.NewStorage())
			run, err := runs.GetRun(ctx, created.Run.RunID)
			if err != nil {
				t.Fatal(err)
			}
			if run.State == runstore.RunInitializing {
				run, err = runs.TransitionRun(ctx, run.RunID, runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"})
				if err != nil {
					t.Fatal(err)
				}
			}
			if run.State == runstore.RunPending {
				run, err = runs.TransitionRun(ctx, run.RunID, runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"})
				if err != nil {
					t.Fatal(err)
				}
			}
			_, err = runs.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{LaneClass: resolved.LaneClassModel, StageExecutionID: "cost-stage", RunID: run.RunID, StageName: "cost-stage", Attempt: 1, StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: json.RawMessage(`{"objective":"cost"}`), StageContextSchemaVersion: contracts.APIVersion, StageContext: runstore.StageContextSnapshot{}})
			if err != nil {
				t.Fatal(err)
			}
			started, _ := json.Marshal(map[string]string{"stageExecutionId": "cost-stage", "sessionId": "cost-session", "invocationId": "cost-invocation"})
			if err := runs.StartPlanner(ctx, runstore.StartPlannerParams{StageExecutionID: "cost-stage", SessionID: "cost-session", InvocationID: "cost-invocation", StateSchemaVersion: contracts.APIVersion, InitialState: json.RawMessage(`{"step":0}`), RunEvent: runstore.RunEventAppend{EventID: "cost-planner-started", EventSchemaVersion: contracts.APIVersion, Kind: runstore.RunEventPlannerStarted, Data: started}, Reason: runstore.Reason{Code: "planner_started"}}); err != nil {
				t.Fatal(err)
			}
			before, err := f.audits.Get(ctx, "owner", f.audit.AuditID)
			if err != nil {
				t.Fatal(err)
			}
			when := time.Date(2026, 11, 8, 0, 0, 0, 0, time.UTC)
			calls := tc.cost.Calls
			e := telemetry.PlannerReportEnvelope{StageExecutionID: "cost-stage", SessionID: "cost-session", InvocationID: "cost-invocation", StartedAt: when.Add(-time.Second), FinishedAt: when, ReportSchemaVersion: contracts.APIVersion, ReceivedAt: when, Report: reporting.ExecutionReport{ReportID: "cost-report", Complete: true, Metrics: reporting.ExecutionMetrics{ModelCalls: &calls, Tools: map[string]reporting.ToolMetrics{}, LLMCost: &tc.cost}, ToolCalls: []reporting.ToolCallRecord{}, Errors: []reporting.ExecutionError{}}}
			reports := NewCostReports(f.pool)
			for range 2 {
				if err := reports.RecordPlannerReport(ctx, e); err != nil {
					t.Fatal(err)
				}
			}
			for scope, id := range map[string]string{"run": run.RunID, "audit": f.audit.AuditID, "project": f.audit.ProjectID} {
				got, err := reports.GetLLMCost(ctx, "owner", scope, id)
				if err != nil || got.Amount == nil || *got.Amount != tc.amount || got.Reports != "1" || got.Calls != tc.calls || got.PricedCalls != tc.calls || got.Basis != tc.basis || got.Coverage != "pending" || got.UnknownReports != "0" || len(got.Activity) != len(tc.cost.Groups) {
					t.Fatalf("%s: %+v %v", scope, got, err)
				}
				if scope == "project" && (got.ChecksAmount == nil || *got.ChecksAmount != tc.amount || got.StandaloneAmount == nil || *got.StandaloneAmount != "0") {
					t.Fatalf("child Run counted twice: %+v", got)
				}
			}
			after, err := f.audits.Get(ctx, "owner", f.audit.AuditID)
			if err != nil {
				t.Fatal(err)
			}
			if after.Revision != before.Revision || !after.UpdatedAt.Equal(before.UpdatedAt) {
				t.Fatal("monetary observation changed authoritative Audit revision")
			}
			if _, _, err := f.audits.Transition(ctx, auditstore.TransitionParams{OwnerID: "owner", AuditID: after.AuditID, ExpectedRevision: after.Revision, ExpectedState: after.State, TargetState: auditstore.AuditPaused, IdempotencyKey: "cost-pause", RequestDigest: "sha256:" + strings.Repeat("b", 64)}); err != nil {
				t.Fatal(err)
			}
			if got, err := reports.GetLLMCost(ctx, "owner", "audit", after.AuditID); err != nil || !got.Pending {
				t.Fatalf("paused outstanding work lost freshness: %+v %v", got, err)
			}
			var raw []byte
			if err := f.pool.QueryRow(ctx, `SELECT llm_cost FROM audit_executions WHERE execution_id=$1`, f.params.ExecutionID).Scan(&raw); err != nil {
				t.Fatal(err)
			}
			snapshot, err := reporting.DecodeLLMCostTotals(raw)
			if err != nil || snapshot.Amount != tc.amount {
				t.Fatalf("retained child cost: %+v %v", snapshot, err)
			}
			items, err := reports.GetAuditExecutionCosts(ctx, "owner", f.audit.AuditID, []string{f.params.ExecutionID})
			if err != nil || len(items) != 1 || items[0].Amount == nil || *items[0].Amount != tc.amount {
				t.Fatalf("bounded Work cost: %+v %v", items, err)
			}
			if _, err := reports.GetAuditExecutionCosts(ctx, "foreign", f.audit.AuditID, []string{f.params.ExecutionID}); err == nil {
				t.Fatal("foreign execution cost readable")
			}
			if _, err := runs.TransitionRun(ctx, run.RunID, runstore.RunRunning, runstore.RunSucceeded, runstore.Reason{Code: "completed"}); err != nil {
				t.Fatal(err)
			}
			settled, err := reports.GetLLMCost(ctx, "owner", "run", run.RunID)
			if err != nil || settled.Coverage != "complete" || settled.Pending || settled.PricedCalls != tc.calls || settled.Amount == nil || *settled.Amount != tc.amount {
				t.Fatalf("settled Run lost complete cost coverage: %+v %v", settled, err)
			}
		})
	}
}
