package runservice

import (
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestSharedPostgresModelTokensSurviveExpiryAndUnpricedWorker(t *testing.T) {
	f := newCostParticipantFixture(t)
	ctx := t.Context()
	if err := f.registerWorker(t); err != nil {
		t.Fatal(err)
	}
	if err := f.participants.StartPlanner(ctx, f.start); err != nil {
		t.Fatal(err)
	}
	record := func(m *reporting.ExecutionMetrics, name string, in, out, total int64) {
		m.PhaseModels = map[string]string{"main": name}
		m.ModelPhases = &reporting.WorkerModelPhases{Main: reporting.WorkerModelUsage{
			ModelCalls: 1, InputTokens: uint64(in), OutputTokens: uint64(out), TotalTokens: uint64(total)}}
		m.InputTokens, m.OutputTokens, m.TotalTokens = &in, &out, &total
	}
	record(&f.planner.Report.Metrics, "A", 900, 100, 1000)
	f.planner.Report.Metrics.LLMCost.Groups[0].Model = "A"
	record(&f.worker.Report.Worker.Metrics, "B", 100, 20, 120)
	f.worker.Report.Worker.Metrics.LLMCost.Groups = []reporting.LLMCostGroup{}
	if err := f.reports.RecordPlannerReport(ctx, f.planner); err != nil {
		t.Fatal(err)
	}
	first, _, _, err := f.runs.ReadLLMCost(ctx, "owner", f.runID)
	if err != nil || first.Usage == nil || first.Usage.Missing != "1" {
		t.Fatalf("missing worker not covered: %+v %v", first.Usage, err)
	}
	for range 2 {
		if err := f.reports.RecordAllocationReport(ctx, f.worker); err != nil {
			t.Fatal(err)
		}
	}
	assertUsage := func() {
		t.Helper()
		data, _, _, err := f.runs.ReadLLMCost(ctx, "owner", f.runID)
		if err != nil || data.Usage == nil || data.Usage.Missing != "0" || data.Usage.Groups["model:A"].Total.Value != "1000" || data.Usage.Groups["model:B"].Total.Value != "120" || data.Usage.Groups["model:B"].Partial != "0" || data.Amount != "0.2" || data.PricedCalls != "1" {
			t.Fatalf("invalid retained usage: %+v %v", data.Usage, err)
		}
	}
	assertUsage()
	f.finishCostRun(t, "0.2", "0", "partial")
	assertUsage()
	spend, err := f.runs.RunSpend(ctx, runstore.SpendQuery{OwnerID: "owner", End: time.Now().UTC().Truncate(24 * time.Hour).Add(24 * time.Hour), Days: 7, Group: "model", Order: "spend", Limit: 10})
	if err != nil || len(spend.Items) != 2 || spend.Items[0].Key != "model:A" || spend.Items[1].Key != "model:B" ||
		spend.Items[0].Usage == nil || spend.Items[1].Usage == nil || spend.Items[0].Usage.Coverage != "complete" || spend.Items[1].Usage.Coverage != "complete" ||
		*spend.Items[0].Usage.Total != "1000" || *spend.Items[1].Usage.Total != "120" || spend.Items[1].Current.Amount != nil {
		t.Fatalf("Spend lost durable usage: %+v %v", spend.Items, err)
	}
}
