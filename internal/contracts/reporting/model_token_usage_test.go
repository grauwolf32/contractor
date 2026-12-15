package reporting

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

func TestSharedModelTokenUsage(t *testing.T) {
	var fixture struct {
		Metrics ExecutionMetrics
		Cases   []struct {
			Models map[string]string
			Valid  bool
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "llm-model-usage.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	for i, c := range fixture.Cases {
		// Encode even an empty map: omitempty would hide the invalid wire case.
		raw, err := json.Marshal(struct {
			ExecutionMetrics
			Models map[string]string `json:"phaseModels"`
		}{fixture.Metrics, c.Models})
		if err != nil {
			t.Fatal(err)
		}
		var received ExecutionMetrics
		if err = strictjson.Decode(raw, &received); err == nil {
			err = received.Validate()
		}
		if (err == nil) != c.Valid {
			t.Fatalf("case %d: %v", i, err)
		}
		if i != 0 {
			continue
		}
		m := received
		report := &CostContribution{ReportID: "one", Complete: true, ReceivedAt: time.Now(), ModelCalls: 2, Cost: m.LLMCost, Usage: received.TokenContribution()}
		total := replaceTokenReport(t, nil, nil, report)
		if c := total.PromptCache; c == nil || c.Hits != "1" || c.Calls != "2" || c.CachedInputTokens != "720" || c.InputTokens != "1000" || c.Covered != "1" {
			t.Fatalf("prompt cache: %+v", c)
		}
		if total.Amount != "0.2" || total.PricedCalls != "1" || total.Usage.Missing != "0" ||
			total.Usage.Groups["model:A"].Total.Value != "1000" || total.Usage.Groups["model:B"].Total.Value != "120" || total.Usage.Groups["model:B"].Partial != "0" {
			t.Fatalf("pricing leaked into token coverage: %+v", total)
		}
	}
}

func replaceTokenReport(t *testing.T, current *LLMCostTotals, prev, report *CostContribution) LLMCostTotals {
	t.Helper()
	raw := []byte("{}")
	if current != nil {
		var err error
		raw, err = json.Marshal(current)
		if err != nil {
			t.Fatal(err)
		}
	}
	snapshot, err := UpdateRunLLMCostTotals(raw, CostDelta{Role: "worker", Previous: prev, Next: report}, false)
	if err != nil {
		t.Fatal(err)
	}
	total, err := DecodeLLMCostTotals([]byte(snapshot.JSON()))
	if err != nil {
		t.Fatal(err)
	}
	return total
}

func TestModelTokenReplacementAndGaps(t *testing.T) {
	v := int64(11)
	zero, one := int64(0), int64(1)
	phase := WorkerModelUsage{ModelCalls: 1, InputTokens: 11, OutputTokens: 0, TotalTokens: 11}
	m := ExecutionMetrics{InputTokens: &v, OutputTokens: &zero, TotalTokens: &v, ModelCalls: &one,
		ModelPhases: &WorkerModelPhases{Main: phase, Summarization: phase},
		PhaseModels: map[string]string{"main": "x", "summarization": "x"},
		Summarizer:  &WorkerSummarizerMetrics{ModelCalls: 1, InputTokens: 11, TotalTokens: 11}}
	missing := &CostContribution{ReceivedAt: time.Now()}
	current := replaceTokenReport(t, nil, nil, missing)
	if current.Usage.Missing != "1" {
		t.Fatal("missing participant hidden")
	}
	partial := &CostContribution{ReportID: "partial", ReceivedAt: time.Now(), ModelCalls: 2, Usage: m.TokenContribution()}
	current = replaceTokenReport(t, &current, missing, partial)
	x := current.Usage.Groups["model:x"]
	if x.Total.Value != "22" || x.Partial != "2" || x.Output.Known != "2" || x.Output.Value != "0" {
		t.Fatalf("wrong partial or summarizer: %+v", x)
	}
	m.ModelPhases.Main.TokenUsageUnavailable = 1
	m.PhaseModels["main"] = "y"
	complete := &CostContribution{ReportID: "complete", Complete: true, ReceivedAt: time.Now(), ModelCalls: 2, Usage: m.TokenContribution()}
	current = replaceTokenReport(t, &current, partial, complete)
	x = current.Usage.Groups["model:x"]
	y := current.Usage.Groups["model:y"]
	if current.Usage.Missing != "0" || x.Total.Value != "11" || x.Partial != "0" || y.Input.Value != "11" || y.Partial != "1" || y.Output.Known != "1" || y.Output.Value != "0" {
		t.Fatalf("wrong replacement: %+v", current.Usage)
	}
	if changed, err := CostContributionChanged(complete, *partial); err != nil || changed {
		t.Fatal("obsolete receipt counted twice")
	}
	if changed, err := CostContributionChanged(complete, *complete); err != nil || changed {
		t.Fatal("replay changed tokens")
	}
	conflict := *complete
	conflict.Usage = partial.Usage
	if _, err := CostContributionChanged(complete, conflict); err == nil {
		t.Fatal("changed attribution accepted on replay")
	}
	m.PhaseModels = nil
	legacy := m.TokenContribution()
	if len(legacy.Groups) != 2 || legacy.Groups[0].Model != "" || legacy.Groups[1].Model != "" {
		t.Fatal("inferred historical selection")
	}
}

func TestModelTokensOverflowStableDuringReplacement(t *testing.T) {
	now := time.Now()
	part := func(i int) *CostContribution {
		v := int64(i + 1)
		id := fmt.Sprintf("m%d", i)
		return &CostContribution{ReportID: id, ReceivedAt: now, ModelCalls: 1, Complete: true, Usage: &TokenContribution{Groups: []TokenObservation{{Model: id, Input: &v, Output: &v, Total: &v}}}}
	}
	total := NewLLMCostTotals(false)
	for i := range 66 {
		total = replaceTokenReport(t, &total, nil, part(i))
	}
	if len(total.Usage.Groups) != 65 || total.Usage.Groups["other"].Total.Value != "131" {
		t.Fatal("overflow lost")
	}
	empty := &CostContribution{ReportID: "free", ReceivedAt: now, Complete: true, Usage: &TokenContribution{Groups: []TokenObservation{}}}
	total = replaceTokenReport(t, &total, part(0), empty)
	total = replaceTokenReport(t, &total, part(64), part(66))
	if total.Usage.Groups["other"].Total.Value != "133" || total.Usage.Groups["model:m0"].Parts != "0" {
		t.Fatal("overflow replacement drift")
	}
}

func TestModelTokenPartialPhasesShareOnlyKnownMeasurements(t *testing.T) {
	zero, calls := int64(0), int64(3)
	partial := WorkerModelUsage{ModelCalls: 1, TokenUsageUnavailable: 1}
	m := ExecutionMetrics{ModelCalls: &calls, InputTokens: &zero, TotalTokens: &zero,
		ModelPhases: &WorkerModelPhases{Main: partial, Compaction: partial, Finalization: partial, Summarization: partial},
		PhaseModels: map[string]string{"main": "x", "compaction": "x", "finalization": "x", "summarization": "x"},
		Summarizer:  &WorkerSummarizerMetrics{ModelCalls: 1, TokenUsageUnavailable: 1}}
	groups := m.TokenContribution().Groups
	if len(groups) != 2 || groups[0].Model != "x" || !groups[0].Partial || groups[0].Input == nil || *groups[0].Input != 0 ||
		groups[0].Total == nil || *groups[0].Total != 0 || groups[0].Output != nil || groups[1].Input != nil || groups[1].Total != nil {
		t.Fatalf("direct zeros or summarizer changed: %+v", groups)
	}
	for _, model := range []string{"y", ""} {
		m.PhaseModels["compaction"] = model
		if model == "" {
			delete(m.PhaseModels, "compaction")
		}
		usage := m.TokenContribution()
		groups = usage.Groups
		if len(groups) != 5 || groups[1].Model != model || usage.validate() != nil {
			t.Fatalf("lost phase assignment: %+v", groups)
		}
		if z := groups[3]; !z.unattributedZero() || z.Input == nil || z.Total == nil || z.Output != nil {
			t.Fatalf("incorrect direct zero: %+v", z)
		}
		for _, g := range []TokenObservation{groups[0], groups[1], groups[2], groups[4]} {
			if g.Input != nil || g.Total != nil || g.Output != nil || !g.Partial {
				t.Fatalf("ambiguous zero attributed to a phase: %+v", g)
			}
		}
		report := &CostContribution{ReportID: "partial", ReceivedAt: time.Now(), ModelCalls: 4, Usage: usage}
		totals := replaceTokenReport(t, nil, nil, report)
		if totals.Usage.Groups["unattributed"].Total.Known != "1" {
			t.Fatal("missing Run zero")
		}
		m.TotalTokens = nil
		next := &CostContribution{ReportID: "final", Complete: true, ReceivedAt: report.ReceivedAt, ModelCalls: 4, Usage: m.TokenContribution()}
		totals = replaceTokenReport(t, &totals, report, next)
		if totals.Usage.Groups["unattributed"].Total.Known != "0" {
			t.Fatal("replaced zero still present")
		}
		m.TotalTokens = &zero
		groups[3].Total = &calls
		if usage.validate() == nil {
			t.Fatal("accepted a fifth chargeable phase")
		}
	}
}

func TestModelTokenFallbackDoesNotInventValues(t *testing.T) {
	zero, one, known := int64(0), int64(1), int64(123)
	m := ExecutionMetrics{ModelCalls: &one, InputTokens: &known, OutputTokens: &zero, TotalTokens: &known,
		PhaseModels: map[string]string{"main": "x"},
		ModelPhases: &WorkerModelPhases{Main: WorkerModelUsage{ModelCalls: 1, InputTokens: 122, TotalTokens: 122}}}
	v := m.TokenContribution()
	if len(v.Groups) != 1 || v.Groups[0].Model != "" || *v.Groups[0].Input != known || !v.Groups[0].Partial {
		t.Fatal("contradictory phase partition attributed to x")
	}
	m.InputTokens, m.OutputTokens, m.TotalTokens = nil, nil, nil
	m.ModelPhases.Main = WorkerModelUsage{ModelCalls: 1, TokenUsageUnavailable: 1}
	v = m.TokenContribution()
	if len(v.Groups) != 1 || v.Groups[0].Model != "x" || v.Groups[0].Input != nil || v.Groups[0].Output != nil || v.Groups[0].Total != nil || !v.Groups[0].Partial {
		t.Fatal("missing response fabricated counters")
	}
	m.ModelPhases.Main = WorkerModelUsage{ModelCalls: 1}
	m.InputTokens, m.OutputTokens, m.TotalTokens = &zero, &zero, &zero
	v = m.TokenContribution()
	if v.Groups[0].Total == nil || *v.Groups[0].Total != 0 || v.Groups[0].Partial {
		t.Fatal("explicit zero lost")
	}
}

func TestPromptCacheLedgerCoverage(t *testing.T) {
	one, input, zero := int64(1), int64(100), int64(0)
	m := ExecutionMetrics{
		ModelCalls: &one, InputTokens: &input, OutputTokens: &zero, TotalTokens: &input, Tools: map[string]ToolMetrics{},
		ModelPhases: &WorkerModelPhases{Main: WorkerModelUsage{ModelCalls: 1, InputTokens: 100, TotalTokens: 100}},
	}
	for _, bad := range []PromptCacheHits{{Hits: 2, CachedInputTokens: 3}, {Hits: 1, CachedInputTokens: 101}, {Hits: 1}, {}} {
		m.PromptCache = map[string]PromptCacheHits{"main": bad}
		if m.Validate() == nil {
			t.Fatalf("impossible cache accepted: %+v", bad)
		}
	}
	now := time.Now()
	m.PromptCache = nil
	miss := &CostContribution{ReportID: "miss", ReceivedAt: now, Complete: true, ModelCalls: 1, Usage: m.TokenContribution()}
	totals := replaceTokenReport(t, nil, nil, miss)
	summary := func() *PromptCacheUsage { return BuildLLMCostSummary("run", "r", totals, false, true, now).PromptCache }
	if c := summary(); c == nil || c.Hits != "0" || c.Calls != "1" || c.Coverage != "complete" || c.InputTokens != "100" {
		t.Fatalf("call without cache count: %+v", c)
	}
	gap := &CostContribution{ReceivedAt: now}
	totals = replaceTokenReport(t, &totals, nil, gap)
	if c := summary(); c.Coverage != "partial" || c.Calls != "1" {
		t.Fatalf("lost report: %+v", c)
	}
	m.PromptCache = map[string]PromptCacheHits{"main": {Hits: 1, CachedInputTokens: 50}}
	hit := &CostContribution{ReportID: "hit", ReceivedAt: now, Complete: true, ModelCalls: 1, Usage: m.TokenContribution()}
	totals = replaceTokenReport(t, &totals, gap, hit)
	if c := summary(); c.Coverage != "complete" || c.Calls != "2" || c.Hits != "1" || c.InputTokens != "200" || c.CachedInputTokens != "50" {
		t.Fatalf("late report: %+v", c)
	}
	hit.Usage.Groups[0].Cache.Calls++
	if hit.Validate() == nil {
		t.Fatal("cache call count drift accepted")
	}
	// An input subtotal alone cannot establish call coverage or erase token usage.
	subtotal := ExecutionMetrics{InputTokens: &input}
	totals = replaceTokenReport(t, &totals, nil, &CostContribution{ReportID: "subtotal", ReceivedAt: now, Complete: true, Usage: subtotal.TokenContribution()})
	if c := summary(); c.Coverage != "partial" || c.InputTokens != "200" || totals.Usage.Groups["unattributed"].Input.Value != "300" {
		t.Fatalf("missing calls: %+v", c)
	}
}
