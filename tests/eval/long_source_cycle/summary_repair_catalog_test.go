package longsourcecycle_test

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
)

func TestSummaryRepairChangesOnlyAuxiliaryCallCeilingAndIdentities(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	repo := filepath.Clean(filepath.Join(filepath.Dir(file), "../../.."))
	root, managed := filepath.Join(t.TempDir(), "configs"), filepath.Join(t.TempDir(), "managed")
	for _, source := range []string{"configs", "configs/evals/long-source-cycle", "configs/evals/long-source-cycle-budget32k", "configs/evals/long-source-summary24-repair"} {
		if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, source))); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := configload.UpdateCatalogLock(root, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	for _, arm := range []string{"control", "candidate"} {
		before, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source32k-"+arm+"@1")
		if err != nil {
			t.Fatal(err)
		}
		after, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source24r-"+arm+"@1")
		if err != nil {
			t.Fatal(err)
		}
		for role, oldWorkflow := range before.Workflows {
			binding := after.Program.Workflows[role]
			binding.Ref = before.Program.Workflows[role].Ref
			after.Program.Workflows[role] = binding
			current := after.Workflows[role]
			for stageName, oldStage := range oldWorkflow.Stages {
				stage := current.Stages[stageName]
				for name, oldAgent := range oldStage.ExecutionConfig.Agents {
					agent := stage.ExecutionConfig.Agents[name]
					if oldAgent.CompactorModelPolicy == nil || agent.CompactorModelPolicy == nil {
						t.Fatal("Explicit old and new auxiliary policies required", arm, role)
					}
					oldPolicy, newPolicy := *oldAgent.CompactorModelPolicy, *agent.CompactorModelPolicy
					if oldPolicy.MaxModelCalls != 1 || newPolicy.MaxModelCalls != 2 || newPolicy.Ref.PolicyID != "eval_long_source_compactor_24krepair" {
						t.Fatal("One extra size-repair call and separate identity required", arm, role)
					}
					newPolicy.Ref, newPolicy.MaxModelCalls = oldPolicy.Ref, oldPolicy.MaxModelCalls
					if !reflect.DeepEqual(oldPolicy, newPolicy) {
						t.Fatal("Other auxiliary model, inference, context or budget changed", arm, role)
					}
					agent.CompactorModelPolicy = oldAgent.CompactorModelPolicy
					stage.ExecutionConfig.Agents[name] = agent
				}
				current.Stages[stageName] = stage
			}
			current.Ref = oldWorkflow.Ref
			if !reflect.DeepEqual(oldWorkflow, current) {
				t.Fatal("Workflow method, main policies, authority, tools or compaction behavior changed", arm, role)
			}
		}
		if !reflect.DeepEqual(before.Program, after.Program) {
			t.Fatal("Formal work caps, continuation, objective or inputs changed", arm)
		}
		smoke, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source24r-"+arm+"-smoke@1")
		if err != nil || smoke.Program.Limits.MaxTasks != 7 || smoke.Program.Limits.MaxSubmittedRuns != 7 || len(smoke.Workflows) != len(after.Workflows) {
			t.Fatal("Seven-Task qualification bounds", arm, err)
		}
		// Resolve again: the normalized comparison above changes only local copies.
		formal, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source24r-"+arm+"@1")
		if err != nil || !reflect.DeepEqual(formal.Workflows, smoke.Workflows) {
			t.Fatal("Qualification must exercise the exact formal Workflow closures", arm, err)
		}
	}
}
