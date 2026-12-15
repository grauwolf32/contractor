package resolved

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestOperationHistoryValidation(t *testing.T) {
	record := func(change func(*ResolvedStage)) []byte {
		t.Helper()
		stage := ResolvedStage{
			Session: contracts.WorkerSessionIsolated, Objective: "Recorded objective",
			Operation: &ServerOperationConfig{Ref: "retired@1", Arguments: map[string]contracts.ToolArgumentBinding{}},
		}
		change(&stage)
		data, err := json.Marshal(stage)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	data := record(func(*ResolvedStage) {})
	if _, err := DecodeResolvedStageSnapshot(data); err == nil {
		t.Fatal("unavailable operation accepted as execution authority")
	}
	if _, err := DecodeStageAttempt(data, false); err == nil {
		t.Fatal("active attempt accepted")
	}
	if view, err := DecodeStageAttempt(data, true); err != nil || view.UnavailableOperation != "retired@1" || view.Objective != "Recorded objective" {
		t.Fatalf("history: %+v %v", view, err)
	}
	for name, change := range map[string]func(*ResolvedStage){
		"malformed selector":        func(s *ResolvedStage) { s.Operation.Ref = "retired" },
		"invalid arguments":         func(s *ResolvedStage) { s.Operation.Arguments = nil },
		"invalid current operation": func(s *ResolvedStage) { s.Operation.Ref = contracts.ArtifactCopyOperation },
		"missing session":           func(s *ResolvedStage) { s.Session = "" },
		"unexpected planner":        func(s *ResolvedStage) { s.ExecutionConfig.Planner = &ResolvedConsumerExecutionConfig{} },
		"missing objective":         func(s *ResolvedStage) { s.Objective = "" },
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := DecodeStageAttempt(record(change), true); err == nil {
				t.Fatal("invalid history accepted")
			}
		})
	}
}
