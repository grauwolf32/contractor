package runstore

import "testing"

// Match the scripted mixed MCP/native Worker: model responses report 8 and
// 15 tokens. Discovery and tool traffic are not model calls. This store-only
// fixture deliberately does not introduce a public Run budget field.
func TestMCPPostgresBudgetCumulativeUsageAndHeldPartial(t *testing.T) {
	pool := budgetFixture(t, 100, 0, 0, 32, false)
	requireBudgetAdmission(t, pool, nil)
	requireTokenPost(t, pool, expectedTokenReport("worker"), false, nil)
	requireRunBalance(t, pool, 32, 68, 68)
	partial := tokenSettlement("worker", "first-model", 8, false)
	requireTokenPost(t, pool, partial, true, nil)
	requireRunBalance(t, pool, 24, 0, 0)
	requireTokenPost(t, pool, partial, false, nil)
	if _, err := NewPostgresStore(pool, nil).RequestRunCancellation(t.Context(), "budget", WorkflowRunCancellation{Code: CancellationUserRequested, RequestedAt: tokenReceiptTime}); err != nil {
		t.Fatal(err)
	}
	pool.Reset()
	requireRunBalance(t, pool, 24, 0, 0)
	final := tokenSettlement("worker", "both-models", 23, true)
	final.Contribution.ModelCalls = 2
	requireTokenPost(t, pool, final, true, nil)
	requireTokenPost(t, pool, final, false, nil)
	requireRunBalance(t, pool, 0, 77, 77)
	totals, _, _, err := NewPostgresStore(pool, nil).ReadLLMCost(t.Context(), "user-1", "budget")
	if err != nil || totals.Usage == nil || totals.Usage.Groups["model:primary"].Total.Value != "23" {
		t.Fatalf("cumulative usage: %+v %v", totals.Usage, err)
	}
}
