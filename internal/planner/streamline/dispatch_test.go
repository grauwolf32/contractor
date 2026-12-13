package streamline

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/memory"
	"github.com/grauwolf32/contractor/internal/planner/stateview"
)

// Start each case immediately after an admitted model selection. Every argument
// and retry crosses the same operation decoder as a Runtime request.
func TestSelectedToolJSONDispatchAndReplay(t *testing.T) {
	for _, profile := range []plannerProfile{streamlineProfile, routerProfile} {
		t.Run(profile.ref, func(t *testing.T) {
			inv := testInvocation("builder")
			prefix := ""
			if profile.routesWorkers {
				inv = testInvocation("builder", "other")
				inv.Stage.Planner = resolved.PlannerRef{PlannerID: "router", Version: "1"}
				prefix = `"worker_name":"builder",`
			}
			binding := inv.Stage.Agents["builder"]
			binding.Template.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "memory-tools", Version: "1"}, Tools: memory.OperationNames()}}
			inv.Stage.Agents["builder"] = binding
			factory, err := newFactory(profile, newFakeSessions(), &fakeWorkerInvoker{}, &fakeInspector{}, unavailableWorkerStateReader{}, newPlannerMemoryArtifactStore(), Limits{})
			if err != nil {
				t.Fatal(err)
			}
			current, err := factory.Create(inv)
			if err != nil {
				t.Fatal(err)
			}
			p := current.(*streamlinePlanner)
			defer p.stateViews.Close()
			for i := range p.workers {
				p.workers[i].workspaceState = p.workers[i].logicalName == "builder"
			}
			call := func(name, raw, want string, wantLimit ...int) map[string]any {
				t.Helper()
				state := newExecutionState(p.limits)
				host := &runtimeHost{planner: p, ctx: t.Context(), state: state, allowed: map[string]struct{}{name: {}}, operation: operationState{phase: toolExpected, tool: name}}
				factory.runtimeHosts.Store("stage-1", host)
				defer factory.runtimeHosts.Delete("stage-1")
				req := contracts.PlannerOperation{APIVersion: contracts.APIVersion, Sequence: 1, Name: name, Arguments: json.RawMessage(raw)}
				execute := func() (contracts.PlannerOperationResult, error) {
					return factory.ExecuteOperation(t.Context(), "stage-1", inv.RuntimeExecutor.AllocationID, req)
				}
				first, err := execute()
				if want == "duplicate" {
					if err == nil && first.Failure == nil || state.nextCall != 0 {
						t.Fatal("duplicate key reached dispatch")
					}
					return nil
				}
				if err != nil || first.Failure != nil {
					t.Fatalf("%s %s: %v %+v", name, raw, err, first.Failure)
				}
				second, err := execute()
				if err != nil || !reflect.DeepEqual(first, second) || state.toolMetrics[name].calls != 1 || len(state.toolCalls) != 1 {
					t.Fatalf("%s: replay changed effect or metric", name)
				}
				if len(wantLimit) > 0 && state.toolCalls[0].Arguments["limit"] != wantLimit[0] {
					t.Fatalf("%s: recorded limit = %v, want %d", raw, state.toolCalls[0].Arguments["limit"], wantLimit[0])
				}
				var body map[string]any
				if err := json.Unmarshal(first.Result, &body); err != nil {
					t.Fatal(err)
				}
				failure, _ := body["error"].(map[string]any)
				if code, _ := failure["code"].(string); code != want {
					t.Fatalf("%s %s: got %q want %q", name, raw, code, want)
				}
				return body
			}
			call(memory.ToolWriteMemory, "{"+prefix+`"name":"note","content":"one","tags":["test"]}`, "")
			call(memory.ToolAppendMemory, "{"+prefix+`"name":"note","content":"two"}`, "")
			if got := call(memory.ToolReadMemory, "{"+prefix+`"name":"note"}`, ""); got["content"] != "one\ntwo" {
				t.Fatal("append replayed twice")
			}
			call(memory.ToolSearchMemory, "{"+prefix+`"tags":["test",2]}`, memory.CodeInvalid)
			call(memory.ToolSearchMemory, "{"+prefix+`"tags":["test"],"extra":1}`, memory.CodeInvalid)
			call(listReadFilesToolName, "{"+prefix+`"limit":1,"limit":2}`, "duplicate")
			for number, recorded := range map[string]int{"0": 0, "1.5": 0, "101": 101, "1e60": 0} {
				call(listReadFilesToolName, "{"+prefix+`"limit":`+number+"}", stateview.CodeRequestInvalid, recorded)
			}
			call(listReadFilesToolName, "{"+prefix+`"limit":1e2}`, stateview.CodeUnavailable)
			raw := "{}"
			if profile.routesWorkers {
				raw = `{"worker_name":"builder"}`
				call(memory.ToolSearchMemory, `{"worker_name":"other","tags":[2]}`, memory.CodeForbidden)
				call(memory.ToolSearchMemory, `{"tags":[2]}`, memory.CodeForbidden)
				call(listReadFilesToolName, `{"worker_name":"other","limit":1.5}`, stateview.CodeUnavailable)
				call(listReadFilesToolName, `{"limit":1.5}`, stateview.CodeUnavailable)
			}
			call(listReadFilesToolName, raw, stateview.CodeUnavailable, 100)
		})
	}
}
