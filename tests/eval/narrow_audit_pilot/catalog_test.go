package narrowauditpilot_test

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
)

func TestPilotPreservesModelToolsScopeAndBudgets(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(t.TempDir(), "configs")
	if err := os.CopyFS(root, os.DirFS(filepath.Join(filepath.Dir(file), "../../../configs"))); err != nil {
		t.Fatal(err)
	}
	managed := filepath.Join(t.TempDir(), "managed")
	snapshot, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	control, err := snapshot.ResolveAuditProfile(context.Background(), "hypothesis-source-cycle@4")
	if err != nil {
		t.Fatal(err)
	}
	candidate, err := snapshot.ResolveAuditProfile(context.Background(), "hypothesis-source-cycle@5")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(control.Program.Limits, candidate.Program.Limits) || !reflect.DeepEqual(control.Program.Inputs, candidate.Program.Inputs) || !reflect.DeepEqual(control.Program.Policy, candidate.Program.Policy) {
		t.Fatal("Audit limits, inputs or authority drift")
	}
	for role, stageName := range map[string]string{"check": "check", "generate": "generate"} {
		oldWorkflow, newWorkflow := control.Workflows[role], candidate.Workflows[role]
		if !reflect.DeepEqual(oldWorkflow.Inputs, newWorkflow.Inputs) || !reflect.DeepEqual(oldWorkflow.Outputs, newWorkflow.Outputs) {
			t.Fatal("Workflow I/O drift", role)
		}
		oldStage, newStage := oldWorkflow.Stages[stageName], newWorkflow.Stages[stageName]
		if !reflect.DeepEqual(oldStage.ExecutionConfig, newStage.ExecutionConfig) {
			t.Fatal("Configured models or budgets changed", role)
		}
		if !reflect.DeepEqual(oldStage.Context, newStage.Context) || !reflect.DeepEqual(oldStage.Result, newStage.Result) || oldStage.Session != newStage.Session || !reflect.DeepEqual(oldStage.Planner, newStage.Planner) {
			t.Fatal("Context, result, session or planner changed", role)
		}
		for name, oldAgent := range oldStage.Agents {
			newAgent := newStage.Agents[name]
			if oldAgent.Namespace != newAgent.Namespace || !reflect.DeepEqual(oldAgent.ContextManagement, newAgent.ContextManagement) || !reflect.DeepEqual(oldAgent.Template.Toolsets, newAgent.Template.Toolsets) || !reflect.DeepEqual(oldAgent.Template.Skills, newAgent.Template.Skills) {
				t.Fatal("Tool, Skill or memory authority changed", role)
			}
			if oldAgent.Template.Instructions.Text == newAgent.Template.Instructions.Text {
				t.Fatal("Missing candidate instructions", role)
			}
		}
	}
	checker := candidate.Workflows["check"].Stages["check"]
	if checker.Agents["checker"].Template.Ref.Version != "10" || len(checker.Instructions.Text) > 500 {
		t.Fatal("Narrow checker contract must be selected once")
	}
	if candidate.Workflows["generate"].Stages["generate"].Agents["generator"].Template.Ref.Version != "4" {
		t.Fatal("Continuation instruction selection")
	}
}

func TestSmokeUsesCandidateClosureWithinFourTasks(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	repo := filepath.Clean(filepath.Join(filepath.Dir(file), "../../.."))
	root := filepath.Join(t.TempDir(), "configs")
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs"))); err != nil {
		t.Fatal(err)
	}
	smoke, err := os.ReadFile(filepath.Join(repo, "configs/evals/narrow-audit-pilot/audit-profiles/eval_narrow_cycle_smoke.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "audit-profiles/eval_narrow_cycle_smoke.yaml"), smoke, 0600); err != nil {
		t.Fatal(err)
	}
	managed := filepath.Join(t.TempDir(), "managed")
	if _, err := configload.UpdateCatalogLock(root, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	candidate, err := snapshot.ResolveAuditProfile(context.Background(), "hypothesis-source-cycle@5")
	if err != nil {
		t.Fatal(err)
	}
	resolved, err := snapshot.ResolveAuditProfile(context.Background(), "eval-narrow-cycle-smoke@1")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(candidate.Workflows, resolved.Workflows) || resolved.Program.Limits.MaxTasks != 4 || resolved.Program.Limits.MaxSubmittedRuns != 4 {
		t.Fatal("Smoke does not exercise the candidate closure within four Tasks/Runs")
	}
}
