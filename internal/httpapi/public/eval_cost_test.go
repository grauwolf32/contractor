package public

import (
	"context"
	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalservice"
	"github.com/grauwolf32/contractor/internal/evalstore"
	"net/http"
	"testing"
)

type evalCostReader struct{ unservedEvals }

func (evalCostReader) ExperimentCost(_ context.Context, owner, id string) (evalstore.ExperimentCost, error) {
	if owner == "" || id != "priced" {
		return evalstore.ExperimentCost{}, evaldomain.Failure("eval_not_found")
	}
	price := "0.00000000001"
	row := evalstore.Spend{Amount: &price, Basis: "mixed", Coverage: "partial", Executions: 2, Priced: 1}
	return evalstore.ExperimentCost{Total: row, Variants: map[string]evalstore.Spend{"baseline": row}}, nil
}
func (evalCostReader) Efficiency(_ context.Context, p evalservice.MemberPageParams) (evalservice.Efficiency, error) {
	if p.OwnerID == "" || p.ExperimentID != "priced" {
		return evalservice.Efficiency{}, evaldomain.Failure("eval_not_found")
	}
	totals := evalstore.EfficiencyTotals{Count: 1, Gaps: 1, Unresolved: 1, A: evalstore.EfficiencyArm{VariantID: "baseline"}, B: evalstore.EfficiencyArm{VariantID: "candidate"}}
	return evalservice.Efficiency{Snapshot: "view-1", Freshness: "current", EfficiencyPage: evalstore.EfficiencyPage{Total: totals, Suites: []evalstore.EfficiencyTotals{}, Items: []evalstore.EfficiencyItem{}, FilteredCount: 0}}, nil
}
func TestPublicEvalCostContract(t *testing.T) {
	f := newHandlerFixtureWithAuth(t, "../../config/testdata/valid", newTestAuthentication(t), mustTestOrigins(t), false, nil, func(s *testServices) { s.Evals = evalCostReader{} })
	router, err := gorillamux.NewRouter(loadPublicOpenAPI(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"llm-cost", "efficiency?filter=lost"} {
		for id, status := range map[string]int{"priced": 200, "foreign": 404} {
			res := serveAndValidatePublicContract(t, router, f.handler, newPublicContractRequest(http.MethodGet, "/v1/eval-experiments/"+id+"/"+path, nil), true)
			if res.Code != status {
				t.Fatalf("expected %d, got %d: %s", status, res.Code, res.Body.String())
			}
		}
	}
}
