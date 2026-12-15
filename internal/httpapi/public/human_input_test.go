package public

import (
	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/runstore"
	"testing"
	"time"
)

func TestHumanInputContract(t *testing.T) {
	router, err := gorillamux.NewRouter(loadPublicOpenAPI(t))
	if err != nil {
		t.Fatal(err)
	}
	f := newHandlerFixture(t)
	calls := 0
	f.runs.inputReply = func(owner, run, key string, reply runstore.InputReply) (runstore.InputAcceptance, error) {
		calls++
		if owner != "user-1" || run != "run-one" || key != "answer" || reply.RequestID != "question" || reply.Choice != "both" {
			t.Fatal("incorrect owner or answer binding")
		}
		return runstore.InputAcceptance{RequestID: reply.RequestID, AcceptedAt: time.Unix(42, 0).UTC()}, nil
	}
	const path = "/v1/runs/run-one/input"
	const valid = `{"requestId":"question","choice":"both"}`
	contractCall(t, router, f.handler, jsonContractRequest("POST", path, valid), 400)
	for _, body := range []string{`{"choice":"both"}`, `{"requestId":"question","choice":"both","owner":"other"}`, `{"requestId":"question","choice":"both","choice":"json"}`, `{"requestId":"question","choice":"two words"}`} {
		contractCall(t, router, f.handler, jsonContractRequest("POST", path, body, "Idempotency-Key", "answer"), 400)
	}
	contractCall(t, router, f.handler, jsonContractRequest("POST", path, valid, "Idempotency-Key", "answer"), 200)
	if calls != 1 {
		t.Fatal("malformed request reached the store")
	}
}
