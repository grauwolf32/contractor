package streamline

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// The same executionState owns Streamline and Router, main and compactor calls.
// Report completeness is independent of token coverage after a cancelled call.
func TestPlannerMixedUsageRetainsKnownSubtotalAndPendingPhase(t *testing.T) {
	for _, phase := range []string{"main", "compaction"} {
		for _, outcome := range []string{"pending", "provider-failure", "known-rejected", "known-budget"} {
			t.Run(phase+"/"+outcome, func(t *testing.T) {
				state := newExecutionState(Limits{MaxModelCalls: 10, MaxTokens: 1000})
				if err := state.beforeModel("main", "primary"); err != nil {
					t.Fatal(err)
				}
				if _, err := state.afterModel(&modelUsage{PromptTokenCount: 8, CandidatesTokenCount: 5, TotalTokenCount: 15}, nil, nil); err != nil {
					t.Fatal(err)
				}
				if err := state.beforeModel(phase, map[string]string{"main": "primary", "compaction": "small"}[phase]); err != nil {
					t.Fatal(err)
				}
				switch outcome {
				case "provider-failure":
					state.providerFailure()
				case "known-rejected":
					state.rejectedGatewayResponse(&modelUsage{PromptTokenCount: 2, CandidatesTokenCount: 1, TotalTokenCount: 4})
				case "known-budget":
					state.limits.MaxTokens = 18
					if err := state.chargeUsage(&modelUsage{PromptTokenCount: 2, CandidatesTokenCount: 1, TotalTokenCount: 4}); err == nil {
						t.Fatal("budget did not fail")
					}
				}
				report := state.report("usage-coverage", time.Second, nil)
				if report.Metrics.PhaseModels["main"] != "primary" || (phase == "compaction" && report.Metrics.PhaseModels[phase] != "small") {
					t.Fatalf("selected models missing: %+v", report.Metrics.PhaseModels)
				}
				want, missing := int64(15), uint64(1)
				if outcome == "known-rejected" || outcome == "known-budget" {
					want, missing = 19, 0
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

func TestPlannerMissingUsageDistinguishesMeasuredZero(t *testing.T) {
	for _, phase := range []string{"main", "compaction"} {
		t.Run(phase, func(t *testing.T) {
			state := newExecutionState(Limits{MaxModelCalls: 3, MaxTokens: 1000})
			idle := state.report("idle", 0, nil).Metrics
			if idle.TotalTokens == nil || *idle.TotalTokens != 0 {
				t.Fatal("no calls should report zero tokens")
			}
			if err := state.beforeModel(phase, "primary"); err != nil {
				t.Fatal(err)
			}
			pending := state.report("pending", 0, nil).Metrics
			if err := pending.Validate(); err != nil {
				t.Fatal(err)
			}
			if pending.InputTokens != nil || pending.OutputTokens != nil || pending.TotalTokens != nil {
				t.Fatalf("unmeasured call: %+v", pending)
			}
			if _, err := state.afterModel(&modelUsage{PromptTokenCount: 8, TotalTokenCount: 8}, nil, nil); err != nil {
				t.Fatal(err)
			}
			if err := state.beforeModel(phase, "primary"); err != nil {
				t.Fatal(err)
			}
			state.providerFailure()
			m := state.report("partial", 0, nil).Metrics
			if err := m.Validate(); err != nil {
				t.Fatal(err)
			}
			if m.OutputTokens == nil || *m.OutputTokens != 0 || m.TotalTokens == nil || *m.TotalTokens != 8 {
				t.Fatalf("measured zero lost: %+v", m)
			}
		})
	}
}

func TestSharedPlannerUsage(t *testing.T) {
	var rows []struct {
		Usage json.RawMessage
		Valid bool
	}
	data := contractstest.ReadFile(t, "api", "testdata", "v1alpha1", "planner-usage-cases.json")
	if err := json.Unmarshal(data, &rows); err != nil || len(rows) == 0 {
		t.Fatalf("usage cases: %v", err)
	}
	for _, row := range rows {
		var usage modelUsage
		if got := strictjson.DecodeNonNull(row.Usage, &usage) == nil && usage.valid(); got != row.Valid {
			t.Errorf("%s accepted=%v", row.Usage, got)
		}
	}
}

func TestPlannerTotalBudgetUsesProviderTotal(t *testing.T) {
	for _, total := range []int32{9999, 10000, 10001} {
		s := newExecutionState(Limits{MaxModelCalls: 3, MaxTokens: 10000})
		if err := s.beforeModel("main", "primary"); err != nil {
			t.Fatal(err)
		}
		_, err := s.afterModel(&modelUsage{PromptTokenCount: 9000, CandidatesTokenCount: 64, TotalTokenCount: total}, nil, nil)
		if (err != nil) != (total > 10000) {
			t.Fatalf("total=%d after model: %v", total, err)
		}
		if got := s.beforeModel("main", "primary"); (got != nil) != (total >= 10000) {
			t.Fatalf("total=%d before model: %v", total, got)
		}
		m := s.report("total", time.Second, nil).Metrics
		if *m.TotalTokens != int64(total) || m.ModelPhases.Main.TotalTokens != uint64(total) {
			t.Fatal(m)
		}
	}
}
