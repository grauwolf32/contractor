package streamline

import (
	"bytes"
	"encoding/json"
	"reflect"
	"slices"
	"sync"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/memory"
	"github.com/grauwolf32/contractor/internal/planner"
)

func TestOperationPhaseMatrix(t *testing.T) {
	tools := []string{addSubtaskToolName, listSubtasksToolName, executeCurrentSubtaskToolName, finishToolName, readContextHistoryToolName}
	tools = append(tools, stateToolNames[:]...)
	tools = append(tools, memory.OperationNames()...)
	allowed := make(map[string]struct{}, len(tools))
	for _, name := range tools {
		allowed[name] = struct{}{}
	}
	names := append([]string{"context", "before_model", "after_model", "model_content", "model_failed", "before_compactor", "after_compactor", "checkpoint", "unknown"}, tools...)
	check := func(s operationState, legal ...string) {
		t.Helper()
		for _, name := range names {
			want := slices.Contains(legal, name)
			if got := s.allows(name, allowed); got != want {
				t.Fatalf("%+v %s allowed=%v", s, name, got)
			}
			if !want {
				// An illegal call must fail before using the plan, storage or budgets.
				h := runtimeHost{operation: s, allowed: allowed}
				_, failure := h.execute(t.Context(), contracts.PlannerOperation{Name: name, Arguments: json.RawMessage(`{}`)})
				if failure == nil || failure.Code != "planner_operation_invalid" || h.operation != s {
					t.Fatalf("forbidden %s in %+v: %v", name, s, failure)
				}
			}
		}
	}
	check(operationState{}, "before_model", "context", "before_compactor")
	check(operationState{phase: mainInFlight}, "model_content", "model_failed", "after_model")
	check(operationState{phase: mainInFlight, captured: true}, "model_failed", "after_model")
	check(operationState{phase: compactorInFlight}, "model_content", "model_failed", "after_compactor")
	check(operationState{phase: compactorInFlight, captured: true}, "model_failed", "after_compactor")
	check(operationState{phase: checkpointPending}, "checkpoint")
	check(operationState{phase: operationClosed})
	check(operationState{phase: toolExpected, tool: "unknown"})
	for _, name := range tools {
		check(operationState{phase: toolExpected, tool: name}, name)
	}
}

func TestOperationLastReplyAndCaptureBoundary(t *testing.T) {
	for _, phase := range []operationPhase{mainInFlight, compactorInFlight} {
		for _, last := range []int{2, contracts.MaxPlannerOperations} {
			f := Factory{runtimeHosts: &sync.Map{}}
			h := &runtimeHost{ctx: t.Context(), planner: &streamlinePlanner{invocation: planner.Invocation{RuntimeExecutor: &contracts.WorkerHandle{AllocationID: "allocation"}}}, sequence: last - 2, operation: operationState{phase: phase}}
			f.runtimeHosts.Store("stage", h)
			req := contracts.PlannerOperation{APIVersion: contracts.APIVersion, Sequence: last - 1, Name: "model_content", Arguments: json.RawMessage(`{"content":"{}"}`)}
			call := func() (contracts.PlannerOperationResult, error) {
				return f.ExecuteOperation(t.Context(), "stage", "allocation", req)
			}
			for i := range 2 {
				reply, err := call()
				if err != nil || (reply.Failure != nil) != (i == 1) {
					t.Fatalf("position %d: %+v %v", req.Sequence, reply, err)
				}
				raw, _ := json.Marshal(req)
				if !bytes.Equal(h.last, raw) || h.sequence != req.Sequence {
					t.Fatal("host retained a different operation")
				}
				replay, err := call()
				if err != nil || !reflect.DeepEqual(reply, replay) {
					t.Fatalf("replay changed: %v", err)
				}
				req.Arguments = json.RawMessage(`{"content":"changed"}`)
				if _, err := call(); err == nil {
					t.Fatal("changed replay accepted")
				}
				req.Arguments = json.RawMessage(`{"content":"{}"}`)
				req.Sequence++
			}
			if h.operation.phase != operationClosed || h.failure == nil || h.failure.Code != "planner_operation_invalid" {
				t.Fatal("second capture did not terminate")
			}
			if _, err := call(); err == nil {
				t.Fatal("continued after failed operation")
			}
			if last == contracts.MaxPlannerOperations && req.Validate() == nil {
				t.Fatal("first excess sequence accepted")
			}
			f.runtimeHosts.Delete("stage")
			req.Sequence--
			if _, err := call(); err == nil {
				t.Fatal("replay survived host removal")
			}
		}
	}
}
