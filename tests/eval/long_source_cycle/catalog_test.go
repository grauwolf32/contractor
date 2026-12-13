package longsourcecycle_test

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func TestLongStudyPreservesMethodsAndUsesCommonCompaction(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	repo := filepath.Clean(filepath.Join(filepath.Dir(file), "../../.."))
	root, managed := filepath.Join(t.TempDir(), "configs"), filepath.Join(t.TempDir(), "managed")
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs"))); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs/evals/long-source-cycle"))); err != nil {
		t.Fatal(err)
	}
	catalogtest.AddHistory(t, root)
	if _, err := configload.UpdateCatalogLock(root, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	for arm, originalVersion := range map[string]string{"control": "4", "candidate": "5"} {
		original, err := snapshot.ResolveAuditProfile(context.Background(), "hypothesis-source-cycle@"+originalVersion)
		if err != nil {
			t.Fatal(err)
		}
		study, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source-"+arm+"@1")
		if err != nil {
			t.Fatal(err)
		}
		if study.Program.Limits.MaxTasks != 60 || study.Program.Limits.MaxSubmittedRuns != 60 || study.Program.Limits.MaxHypotheses != 40 || study.Program.Limits.MaxAttempts != 1 || study.Program.Limits.DeadlineSeconds != 21600 {
			t.Fatal("Long study work bounds drift", arm)
		}
		if !reflect.DeepEqual(original.Program.Inputs, study.Program.Inputs) || !reflect.DeepEqual(original.Program.Policy, study.Program.Policy) || !reflect.DeepEqual(original.Program.InitialWork, study.Program.InitialWork) {
			t.Fatal("Input, authority or discovery objective changed", arm)
		}
		for role, previous := range original.Workflows {
			current := study.Workflows[role]
			if !reflect.DeepEqual(previous.Inputs, current.Inputs) || !reflect.DeepEqual(previous.Outputs, current.Outputs) {
				t.Fatal("Workflow I/O changed", arm, role)
			}
			for stageName, before := range previous.Stages {
				after := current.Stages[stageName]
				if !reflect.DeepEqual(before.Instructions, after.Instructions) || before.Objective != after.Objective || !reflect.DeepEqual(before.Context, after.Context) || !reflect.DeepEqual(before.Result, after.Result) || !reflect.DeepEqual(before.Planner, after.Planner) || before.Session != after.Session {
					t.Fatal("Method, context, completion or execution ownership changed", arm, role)
				}
				for name, oldAgent := range before.Agents {
					newAgent := after.Agents[name]
					if !reflect.DeepEqual(oldAgent.Template, newAgent.Template) || oldAgent.Namespace != newAgent.Namespace || oldAgent.ContextManagement.IsCompact() {
						t.Fatal("Original method/template changed or baseline already compacted", arm, role)
					}
					policy := newAgent.ContextManagement
					if !policy.IsCompact() || policy.ContextWindowRatio != 0.125 || policy.KeepRecentGroups != 1 || policy.MaxCompactions != 8 || policy.IncludeReasoning {
						t.Fatal("Controlled checkpoint policy differs", arm, role)
					}
					oldExecution, newExecution := before.ExecutionConfig.Agents[name], after.ExecutionConfig.Agents[name]
					if !reflect.DeepEqual(oldExecution.ModelPolicy, newExecution.ModelPolicy) || !reflect.DeepEqual(oldExecution.LLMGateway, newExecution.LLMGateway) || !reflect.DeepEqual(oldExecution.Credential, newExecution.Credential) {
						t.Fatal("Main model/budget/route changed", arm, role)
					}
					if newExecution.CompactorModelPolicy == nil || !strings.HasPrefix(newExecution.CompactorModelPolicy.Model, "lm_studio/qwen4-35b-a3b-abliterated@5b575331d2f5ddf4/") || newExecution.SummarizerModelPolicy != nil {
						t.Fatal("Compactor does not select the same Qwen upstream", arm, role)
					}
				}
			}
		}
		smoke, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source-"+arm+"-smoke@1")
		if err != nil || !reflect.DeepEqual(study.Workflows, smoke.Workflows) || smoke.Program.Limits.MaxTasks != 4 || smoke.Program.Limits.MaxSubmittedRuns != 4 {
			t.Fatal("Bounded qualification must use the exact formal Workflow closures", arm, err)
		}
	}
}
