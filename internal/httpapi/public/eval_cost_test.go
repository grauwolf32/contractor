package public

import (
	"context"
	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/evaldomain"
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
func TestPublicEvalCostContract(t *testing.T) {
	f := newHandlerFixtureWithAuth(t, "../../config/testdata/valid", newTestAuthentication(t), mustTestOrigins(t), false, nil, func(s *testServices) { s.Evals = evalCostReader{} })
	router, err := gorillamux.NewRouter(loadPublicOpenAPI(t))
	if err != nil {
		t.Fatal(err)
	}
	for id, status := range map[string]int{"priced": 200, "foreign": 404} {
		res := serveAndValidatePublicContract(t, router, f.handler, newPublicContractRequest(http.MethodGet, "/v1/eval-experiments/"+id+"/llm-cost", nil), true)
		if res.Code != status {
			t.Fatalf("expected %d, got %d: %s", status, res.Code, res.Body.String())
		}
	}
}
