package streamline

import (
	"testing"
	"time"
)

// The same executionState owns Streamline and Router, main and compactor calls.
// Report completeness is independent of token coverage after a cancelled call.
func TestPlannerMixedUsageRetainsKnownSubtotalAndPendingPhase(t *testing.T) {
	for _, phase := range []string{"main", "compaction"} {
		for _, outcome := range []string{"pending", "provider-failure", "known-rejected", "known-budget"} {
			t.Run(phase+"/"+outcome, func(t *testing.T) {
				state := newExecutionState(Limits{MaxModelCalls: 10, MaxTokens: 1000})
				if err := state.beforeModel("main"); err != nil {
					t.Fatal(err)
				}
				if _, err := state.afterModel(&modelUsage{PromptTokenCount: 8, CandidatesTokenCount: 5}, nil, nil); err != nil {
					t.Fatal(err)
				}
				if err := state.beforeModel(phase); err != nil {
					t.Fatal(err)
				}
				switch outcome {
				case "provider-failure":
					state.providerFailure()
				case "known-rejected":
					state.rejectedGatewayResponse(&modelUsage{PromptTokenCount: 2, CandidatesTokenCount: 1})
				case "known-budget":
					state.limits.MaxTokens = 14
					if err := state.chargeUsage(&modelUsage{PromptTokenCount: 2, CandidatesTokenCount: 1}); err == nil {
						t.Fatal("budget did not fail")
					}
				}
				report := state.report("usage-coverage", time.Second, nil)
				want, missing := int64(13), uint64(1)
				if outcome == "known-rejected" || outcome == "known-budget" {
					want, missing = 16, 0
				}
				if *report.Metrics.TotalTokens != want || *report.Metrics.ModelCalls != 2 || !report.Complete {
					t.Fatalf("known subtotal lost: %+v", report)
				}
				phases := report.Metrics.ModelPhases
				got := phases.Main.TokenUsageUnavailable + phases.Compaction.TokenUsageUnavailable
				if got != missing || phase == "compaction" && phases.Compaction.TokenUsageUnavailable != missing {
					t.Fatalf("wrong phase coverage: %+v", phases)
				}
				if err := report.Metrics.Validate(); err != nil {
					t.Fatal(err)
				}
			})
		}
	}
}
