package reporting

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"
)

func costTestContribution(id, amount string, complete bool) *CostContribution {
	return &CostContribution{ReportID: id, ReceivedAt: time.Date(2026, 11, 8, 0, 0, 0, 0, time.UTC), Complete: complete, ModelCalls: 1, Cost: &LLMCost{Currency: "USD", Calls: 1, Groups: []LLMCostGroup{{Model: "model", Phase: "main", Source: "provider", Calls: 1, Amount: amount}}}}
}

func TestExpectedCostReportSlotCannotHideLostOrLateReports(t *testing.T) {
	now := time.Now().UTC()
	expected := CostContribution{ReceivedAt: now}
	total := NewLLMCostTotals(false)
	if err := total.ReplaceCostContribution(nil, &expected, "worker", false, now); err != nil {
		t.Fatal(err)
	}
	if total.UpdatedAt != nil {
		t.Fatal("registration invented an execution observation time")
	}
	if got := BuildLLMCostSummary("run", "run", total, false, true, now); got.Amount != nil || got.Coverage != "unavailable" || got.Reports != "1" || got.UnknownReports != "1" {
		t.Fatalf("unreceived report claimed free work: %+v", got)
	}
	planner := costTestContribution("planner", "0.2", true)
	if err := total.ReplaceCostContribution(nil, planner, "planner", false, now); err != nil {
		t.Fatal(err)
	}
	if err := total.ReplaceCostContribution(nil, &expected, "worker", false, now.Add(time.Hour)); err != nil {
		t.Fatal(err)
	}
	if total.UpdatedAt == nil || !total.UpdatedAt.Equal(now) {
		t.Fatal("registration advanced last execution observation")
	}
	if err := total.ReplaceCostContribution(&expected, nil, "worker", false, now); err != nil {
		t.Fatal(err)
	}
	if got := BuildLLMCostSummary("run", "run", total, false, true, now); got.Amount == nil || *got.Amount != "0.2" || got.Coverage != "partial" || got.UnknownReports != "1" {
		t.Fatalf("complete Planner hid missing Worker: %+v", got)
	}
	for _, complete := range []bool{false, true} {
		report := costTestContribution("worker", "0.1", complete) // Deliberately earlier than registration.
		if changed, err := CostContributionChanged(&expected, *report); err != nil || !changed {
			t.Fatalf("late report not accepted: %v %v", changed, err)
		}
		if changed, err := CostContributionChanged(report, expected); err != nil || changed {
			t.Fatalf("registration replaced observation: %v %v", changed, err)
		}
	}
	if changed, err := CostContributionChanged(&expected, CostContribution{ReceivedAt: now.Add(time.Hour)}); err != nil || changed {
		t.Fatalf("registration replay added a slot: %v %v", changed, err)
	}
	for _, invalid := range []CostContribution{
		{ReceivedAt: now, Complete: true}, {ReceivedAt: now, ModelCalls: 1},
		{ReceivedAt: now, Cost: &LLMCost{Currency: "USD", Groups: []LLMCostGroup{}}},
	} {
		if err := invalid.Validate(); err == nil {
			t.Fatalf("unreceived slot accepted observation: %+v", invalid)
		}
	}
}

func TestLLMCostTotalsReplaceAndPreparedBreakdowns(t *testing.T) {
	total := NewLLMCostTotals(false)
	first := costTestContribution("partial", "0.1", false)
	if err := total.ReplaceCostContribution(nil, first, "worker", true, first.ReceivedAt); err != nil {
		t.Fatal(err)
	}
	if total.Amount != "0.1" || total.UnknownReports != "1" {
		t.Fatalf("partial: %+v", total)
	}
	next := costTestContribution("complete", "0.2", true)
	if err := total.ReplaceCostContribution(first, next, "worker", true, next.ReceivedAt); err != nil {
		t.Fatal(err)
	}
	if total.Amount != "0.2" || total.Reports != "1" || total.UnknownReports != "0" || total.ChecksAmount != "0.2" {
		t.Fatalf("replacement: %+v", total)
	}
	if changed, err := CostContributionChanged(next, *next); err != nil || changed {
		t.Fatalf("replay: %v %v", changed, err)
	}
	stale := *first
	stale.ReportID = next.ReportID
	if changed, err := CostContributionChanged(next, stale); err != nil || changed {
		t.Fatalf("placeholder overwrote complete: %v %v", changed, err)
	}
	standalone := costTestContribution("other", "0.00000625", true)
	if err := total.ReplaceCostContribution(nil, standalone, "planner", false, next.ReceivedAt); err != nil {
		t.Fatal(err)
	}
	response := BuildLLMCostSummary("project", "project", total, false, true, next.ReceivedAt)
	if response.Amount == nil || *response.Amount != "0.20000625" || response.Coverage != "complete" || response.Basis != "reported" || len(response.Activity) != 2 || len(response.Models) != 1 || response.Models[0].Amount != "0.20000625" {
		t.Fatalf("summary: %+v", response)
	}
	total.HistoricalGap = true
	if got := BuildLLMCostSummary("project", "project", total, false, true, next.ReceivedAt); got.Coverage != "partial" {
		t.Fatalf("historical data invented: %+v", got)
	}
}

func TestLLMCostAggregateRemainderIsBoundedAndReversible(t *testing.T) {
	total := NewLLMCostTotals(false)
	for i := 0; i < 1000; i++ {
		c := costTestContribution(fmt.Sprint(i), "0.1", true)
		c.Cost.Groups[0].Model = fmt.Sprintf("model-%04d", i)
		if err := total.ReplaceCostContribution(nil, c, "worker", false, c.ReceivedAt); err != nil {
			t.Fatal(err)
		}
	}
	if len(total.Groups) != 49 || total.Amount != "100" || total.Calls != "1000" {
		t.Fatalf("unbounded/inexact aggregate: %+v", total)
	}
	old := costTestContribution("old", "0.1", true)
	old.Cost.Groups[0].Model = "model-0999"
	next := costTestContribution("new", "0.2", true)
	next.Cost.Groups[0].Model = "model-0999"
	if err := total.ReplaceCostContribution(old, next, "worker", false, next.ReceivedAt); err != nil {
		t.Fatal(err)
	}
	if total.Amount != "100.1" || len(total.Groups) != 49 {
		t.Fatalf("remainder replacement: %+v", total)
	}
}

func TestLLMCostSummaryDoesNotFabricateMissingHistoryOrRoundSmallCosts(t *testing.T) {
	now := time.Date(2026, 11, 8, 0, 0, 0, 0, time.UTC)
	for _, test := range []struct {
		name             string
		total            LLMCostTotals
		pending, hasWork bool
		coverage         string
		known            bool
	}{
		{"new empty", NewLLMCostTotals(false), false, false, "complete", true},
		{"unreported work", NewLLMCostTotals(false), false, true, "unavailable", false},
		{"historical", NewLLMCostTotals(true), false, false, "unavailable", false},
	} {
		t.Run(test.name, func(t *testing.T) {
			got := BuildLLMCostSummary("project", "project", test.total, test.pending, test.hasWork, now)
			if got.Coverage != test.coverage || (got.Amount != nil) != test.known {
				t.Fatalf("summary %+v", got)
			}
		})
	}
	total := NewLLMCostTotals(false)
	c := costTestContribution("report", "0.000000000000000001", true)
	if err := total.ReplaceCostContribution(nil, c, "planner", true, now); err != nil {
		t.Fatal(err)
	}
	got := BuildLLMCostSummary("audit", "audit", total, true, true, now)
	if got.Coverage != "pending" || got.Amount == nil || *got.Amount != "0.000000000000000001" {
		t.Fatalf("tiny cost lost: %+v", got)
	}
	total.Amount = "0"
	if err := total.Validate(); err == nil {
		t.Fatal("inconsistent aggregate accepted")
	}
}

func TestCountedContributionCannotLoseLogicalCalls(t *testing.T) {
	c := costTestContribution("cost", "0.1", true)
	c.ModelCalls = 7
	raw, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := DecodeCostContribution(raw); err == nil {
		t.Fatal("stored contribution hid six calls")
	}
	totals := NewLLMCostTotals(false)
	if err := totals.ReplaceCostContribution(nil, c, "worker", false, c.ReceivedAt); err == nil {
		t.Fatal("invalid contribution applied")
	}
	c.Cost.Calls = 7
	if err := totals.ReplaceCostContribution(nil, c, "worker", false, c.ReceivedAt); err != nil {
		t.Fatal(err)
	}
	if totals.Calls != "7" || totals.PricedCalls != "1" {
		t.Fatal(totals)
	}
}

func TestStoredCostUpdateRejectsInvalidInputAndOverflow(t *testing.T) {
	next := costTestContribution("next", "0.1", true)
	for _, raw := range []string{`{"currency":"EUR"}`, `{"currency":"USD","currency":"USD"}`} {
		if _, err := UpdateLLMCostTotals([]byte(raw), CostDelta{Role: "worker", Next: next}, false); err == nil {
			t.Fatalf("invalid aggregate accepted: %s", raw)
		}
	}
	// A legal aggregate at its counter bound must not yield an invalid snapshot.
	full := NewLLMCostTotals(false)
	full.Reports = strings.Repeat("9", 38)
	raw, err := json.Marshal(full)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = DecodeLLMCostTotals(raw); err != nil {
		t.Fatal(err)
	}
	if _, err = UpdateLLMCostTotals(raw, CostDelta{Role: "worker", Next: next}, false); err == nil {
		t.Fatal("counter overflow accepted")
	}
}

func BenchmarkUpdateLLMCostTotals(b *testing.B) {
	for _, n := range []int{1, 16, 48} {
		b.Run(fmt.Sprintf("%d-groups", n), func(b *testing.B) {
			prior := costTestContribution("prior", "0.00123456789", true)
			prior.ModelCalls, prior.Cost.Calls = int64(n), int64(n)
			group := prior.Cost.Groups[0]
			prior.Cost.Groups = nil
			for i := range n {
				group.Model = fmt.Sprintf("model-%03d", i)
				prior.Cost.Groups = append(prior.Cost.Groups, group)
			}
			seed, err := UpdateLLMCostTotals([]byte("{}"), CostDelta{Role: "worker", Next: prior}, false)
			if err != nil {
				b.Fatal(err)
			}
			raw := []byte(seed.JSON())
			next := costTestContribution("next", "0.00123456789", true)
			next.Cost.Groups[0].Model = "model-000"
			b.ReportAllocs()
			for b.Loop() {
				if _, err := UpdateLLMCostTotals(raw, CostDelta{Role: "worker", Next: next}, false); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExpectedCostReportDiscardRejectsInvalidDeltas(t *testing.T) {
	for _, d := range []CostDelta{
		{Role: "worker", Discarded: 1}, // empty aggregate
		{Role: "planner", Discarded: 1},
		{Role: "worker", Discarded: -1},
		{Role: "worker", Discarded: 1, Next: costTestContribution("next", "0.1", true)},
	} {
		if _, err := UpdateRunLLMCostTotals([]byte("{}"), d, false); err == nil {
			t.Fatalf("invalid discard accepted: %+v", d)
		}
	}
}
