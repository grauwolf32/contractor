package longsourcecycle_test

import (
	"context"
	"reflect"
	"testing"
)

func TestCapacityRepeatChangesOnlyAuxiliaryOutputAndResearchIdentities(t *testing.T) {
	snapshot := currentStudyCatalog(t)
	for _, arm := range []string{"control", "candidate"} {
		before, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source-"+arm+"@2")
		if err != nil {
			t.Fatal(err)
		}
		after, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source32k-"+arm+"@2")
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
					if oldPolicy.MaxOutputTokens != 8192 || newPolicy.MaxOutputTokens != 32768 || newPolicy.Ref.PolicyID != "eval_long_source_compactor_32k" {
						t.Fatal("Fourfold auxiliary output capacity and separate identity required", arm, role)
					}
					newPolicy.Ref, newPolicy.MaxOutputTokens = oldPolicy.Ref, oldPolicy.MaxOutputTokens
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
		smoke, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source32k-"+arm+"-smoke@2")
		if err != nil || smoke.Program.Limits.MaxTasks != 7 || smoke.Program.Limits.MaxSubmittedRuns != 7 || len(smoke.Workflows) != len(after.Workflows) {
			t.Fatal("Seven-Task qualification bounds", arm, err)
		}
		// Resolve again: the normalized comparison above changes only local copies.
		formal, err := snapshot.ResolveAuditProfile(context.Background(), "eval-long-source32k-"+arm+"@2")
		if err != nil || !reflect.DeepEqual(formal.Workflows, smoke.Workflows) {
			t.Fatal("Qualification must exercise the exact formal Workflow closures", arm, err)
		}
	}
}
