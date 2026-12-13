package streamline

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

func TestPostgresRuntimePlannerFinishArgumentFeedback(t *testing.T) {
	invalid := []string{
		`{"outcome":"succeeded","artifacts":"[{\"namespace\":\"builder\",\"name\":\"result\"}]"}`,
		`{"outcome":"succeeded","artifacts":[]}`,
		`{"outcome":"succeeded","artifacts":{"result":{"from":{"namespace":"builder","name":"result"},"mediaTypes":["application/json"]}}}`,
		`{"outcome":"succeeded","artifacts":{"result":{"namespace":"builder","name":"result","revision":"private-parser-marker"}}}`,
		`{"outcome":"succeeded","Summary":"private-parser-marker"}`,
		`{"outcome":"succeeded","summary":"first","summary":"private-parser-marker"}`,
		`{"outcome":"succeeded","summary":42}`,
	}
	for _, profile := range []string{"streamline", "router"} {
		for _, mode := range []string{"correct", "budget", "unselected"} {
			t.Run(profile+"/"+mode, func(t *testing.T) {
				pool := isolatedStreamlinePool(t, t.Context())
				store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
				createPreparingStreamlineStage(t, t.Context(), store)
				workers := appendProbeWorkers()
				var f *Factory
				invoker := runtimeInvokerFunc(func(ctx context.Context, name string, handle contracts.WorkerHandle, req contracts.StageContentRequest) (contracts.WorkerCompletion, error) {
					if !handle.WorkerRuntimeRef.IsPlanner() {
						return workers.Invoke(ctx, name, handle, req)
					}
					sequence := 0
					op := func(name, args string) contracts.PlannerOperationResult {
						t.Helper()
						sequence++
						request := contracts.PlannerOperation{APIVersion: contracts.APIVersion, Sequence: sequence, Name: name, Arguments: json.RawMessage(args)}
						if _, err := f.ExecuteOperation(ctx, "stage-1", "wrong-allocation", request); err == nil {
							t.Fatal("foreign allocation admitted")
						}
						future := request
						future.Sequence++
						if _, err := f.ExecuteOperation(ctx, "stage-1", handle.AllocationID, future); err == nil {
							t.Fatal("future sequence admitted")
						}
						reply, err := f.ExecuteOperation(ctx, "stage-1", handle.AllocationID, request)
						if err != nil {
							t.Fatal(err)
						}
						replay, err := f.ExecuteOperation(ctx, "stage-1", handle.AllocationID, request)
						if err != nil || !reflect.DeepEqual(reply, replay) {
							t.Fatalf("replay changed: %v", err)
						}
						return reply
					}
					selectTool := func(name string) {
						t.Helper()
						if r := op("before_model", `{"retainedBytes":0}`); r.Failure != nil {
							t.Fatal(r.Failure)
						}
						if r := op("after_model", `{"usage":{"inputTokens":7,"outputTokens":3,"cachedTokens":0,"totalTokens":10},"calls":["`+name+`"]}`); r.Failure != nil {
							t.Fatal(r.Failure)
						}
					}
					selectTool(addSubtaskToolName)
					op(addSubtaskToolName, `{"objective":"Read input","instructions":"Complete bounded work"}`)
					selectTool(executeCurrentSubtaskToolName)
					args := `{"subtask_id":"0"}`
					if profile == "router" {
						args = `{"subtask_id":"0","worker_name":"builder"}`
					}
					op(executeCurrentSubtaskToolName, args)
					if mode == "unselected" {
						if r := op(finishToolName, invalid[0]); r.Failure == nil || r.Failure.Code != "planner_operation_invalid" {
							t.Fatalf("unselected finish softened: %+v", r)
						}
						return workerCompletion("0", "Complete", nil), nil
					}
					for _, args := range invalid {
						selectTool(finishToolName)
						r := op(finishToolName, args)
						var feedback completionToolOutput
						if err := json.Unmarshal(r.Result, &feedback); err != nil {
							t.Fatal(err)
						}
						if r.Failure != nil || r.Stop || r.Escalate || feedback.Accepted || feedback.Error == nil || feedback.Error.Code != "finish_rejected" || strings.Contains(string(r.Result), "private-parser-marker") {
							t.Fatalf("unsafe or terminal rejection: %+v %s", r, r.Result)
						}
					}
					if mode == "budget" {
						if r := op("before_model", `{"retainedBytes":0}`); r.Failure == nil || r.Failure.Code != "planner_model_call_limit" {
							t.Fatalf("correction renewed budget: %+v", r)
						}
					} else {
						selectTool(finishToolName)
						if r := op(finishToolName, `{"outcome":"succeeded","summary":"Complete","artifacts":{}}`); r.Failure != nil || !r.Stop || !r.Escalate {
							t.Fatalf("corrected finish failed: %+v", r)
						}
					}
					return workerCompletion("0", "Complete", nil), nil
				})
				f = runtimeTestFactory(t, profile, migrationBoundarySession(t, store), invoker)
				inv := appendProbeInvocation(profile)
				inv.ModelAccess.ModelPolicy.MaxModelCalls = 3 + len(invalid)
				if mode == "budget" {
					inv.ModelAccess.ModelPolicy.MaxModelCalls--
				}
				p, err := f.Create(inv)
				if err != nil {
					t.Fatal(err)
				}
				result, err := p.Run(t.Context())
				if mode == "correct" {
					if err != nil || result.Outcome != stageresult.StageSucceeded {
						t.Fatalf("completion lost: %+v %v", result, err)
					}
				} else {
					want := "planner_model_call_limit"
					if mode == "unselected" {
						want = "planner_operation_invalid"
					}
					assertPlannerCode(t, err, want)
				}
				if len(workers.bindingCalls()) != 1 {
					t.Fatal("completed Worker work repeated")
				}
				report, _ := p.(planner.ReportProvider).ExecutionReport()
				calls := int64(2 + len(invalid))
				if mode == "correct" {
					calls++
				}
				if mode == "unselected" {
					calls = 2
				}
				if report.Metrics.ModelCalls == nil || *report.Metrics.ModelCalls != calls || report.Metrics.TotalTokens == nil || *report.Metrics.TotalTokens != calls*10 {
					t.Fatalf("usage changed by replay: %+v", report.Metrics)
				}
				if mode != "unselected" && (report.Metrics.Tools[finishToolName].Failed == nil || *report.Metrics.Tools[finishToolName].Failed != int64(len(invalid))) {
					t.Fatalf("rejections double counted: %+v", report.Metrics.Tools)
				}
			})
		}
	}
}
