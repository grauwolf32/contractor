package contracts_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedCompactorCallPolicy(t *testing.T) {
	var fixture struct {
		Cases []struct {
			Calls   int  `json:"calls"`
			Worker  bool `json:"workerValid"`
			Planner bool `json:"plannerValid"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "compactor-policy-cases.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	for _, c := range fixture.Cases {
		policy := contracts.ResolvedModelPolicy{
			Ref:   contracts.ModelPolicyRef{PolicyID: "compactor", Version: "1", Digest: "sha256:" + strings.Repeat("a", 64)},
			Model: "test-model", ContextWindowTokens: 131072, MaxOutputTokens: 2048, MaxTotalTokens: 140000, MaxModelCalls: c.Calls,
		}
		if got := policy.ValidateForWorkerCompactor() == nil; got != c.Worker {
			t.Errorf("Worker calls%d: got%v want%v", c.Calls, got, c.Worker)
		}
		if got := policy.ValidateForCompactor() == nil; got != c.Planner {
			t.Errorf("Planner calls%d: got%v want%v", c.Calls, got, c.Planner)
		}
		// Both actual allocation consumers use these owner validators.
		worker := contracts.WorkerContextManagement{Strategy: contracts.ContextStrategyCompact, WorkerCompaction: &contracts.WorkerCompaction{
			Instructions: contracts.ResolvedInstructions{Ref: "instructions/compact.md", Digest: "sha256:" + strings.Repeat("b", 64), Text: "Compact."}, ContextWindowRatio: 0.5, KeepRecentGroups: 1, MaxCompactions: 8,
		}}
		ctx := contracts.AllocationContext{Template: contracts.ResolvedAgentTemplate{Runtime: contracts.WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}}, SessionMode: contracts.WorkerSessionIsolated, WorkerPolicy: policy, CompactorModelPolicy: &policy}
		if got := worker.ValidateAllocation(ctx) == nil; got != c.Worker {
			t.Errorf("allocation calls%d: got%v want%v", c.Calls, got, c.Worker)
		}
	}
}
