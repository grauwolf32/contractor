package streamline

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	plannermemory "github.com/grauwolf32/contractor/internal/memory"
)

func TestRuntimeFinishAcceptsSchemaDeclaredNullableError(t *testing.T) {
	shape, err := jsonschema.For[finishArgs](nil)
	if err != nil {
		t.Fatal(err)
	}
	schema, err := shape.Resolve(nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, raw := range []string{
		`{"outcome":"succeeded","summary":"Complete","artifacts":{}}`,
		`{"outcome":"succeeded","summary":"Complete","artifacts":{},"error":null}`,
		`{"outcome":"failed","summary":"Blocked","artifacts":{},"error":{"code":"blocked","message":"Required input unavailable","retryable":false}}`,
	} {
		var value any
		if err := json.Unmarshal([]byte(raw), &value); err != nil {
			t.Fatal(err)
		}
		if err := schema.Validate(value); err != nil {
			t.Fatalf("published finish schema rejected fixture: %v", err)
		}
		var args finishArgs
		if err := strictjson.DecodeNonNull([]byte(raw), &args); err != nil {
			t.Fatalf("typed finish decoder rejected schema-valid arguments: %v", err)
		}
	}
	for _, raw := range []string{
		`{"outcome":null,"summary":"Complete","artifacts":{},"error":null}`,
		`{"outcome":"succeeded","summary":"Complete","artifacts":null,"error":null}`,
		`{"outcome":"failed","summary":"Blocked","artifacts":{},"error":{"code":null,"message":"Blocked","retryable":false}}`,
		`{"outcome":"succeeded","summary":"Complete","artifacts":{},"error":null,"error":null}`,
	} {
		var args finishArgs
		if err := strictjson.DecodeNonNull([]byte(raw), &args); err == nil {
			t.Fatal("typed finish decoder accepted malformed arguments")
		}
	}
}

func TestRuntimeToolDeclarationsKeepExactWorkerScopes(t *testing.T) {
	for _, count := range []int{1, 2, 3, 64} {
		t.Run(fmt.Sprint(count), func(t *testing.T) {
			names := make([]string, count)
			for i := range names {
				names[i] = fmt.Sprintf("worker_%02d", i)
			}
			invocation := testInvocation(names...)
			invocation.Stage.Planner = resolved.PlannerRef{PlannerID: "router", Version: "1"}
			binding := invocation.Stage.Agents[names[0]]
			binding.Template.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "memory-tools", Version: "1"}, Tools: []string{"read_memory"}}}
			invocation.Stage.Agents[names[0]] = binding
			factory, err := NewRuntimeFactoryWithMemory(newFakeSessions(), &fakeWorkerInvoker{}, &fakeInspector{}, unavailableWorkerStateReader{}, newPlannerMemoryArtifactStore(), Limits{})
			if err != nil {
				t.Fatal(err)
			}
			current, err := factory.CreateRouter(invocation)
			if err != nil {
				t.Fatal(err)
			}
			p := current.(*streamlinePlanner)
			defer p.stateViews.Close()
			tools, _, err := p.buildTools()
			if err != nil {
				t.Fatal(err)
			}
			seen := map[string]bool{}
			for _, tool := range tools {
				seen[tool.Name] = true
				var shape struct {
					Properties map[string]struct{ Enum []string }
					Required   []string
				}
				if err := json.Unmarshal(tool.Parameters, &shape); err != nil {
					t.Fatal(err)
				}
				switch tool.Name {
				case executeCurrentSubtaskToolName, getWorkerToolUsageToolName:
					if got := shape.Properties["worker_name"].Enum; len(got) != count {
						t.Fatalf("%s: enum %v", tool.Name, got)
					}
				case "read_memory":
					if got := shape.Properties["worker_name"].Enum; len(got) != 1 || got[0] != names[0] {
						t.Fatal("Memory granted to an ineligible Worker", got)
					}
				}
			}
			for _, name := range plannermemory.OperationNames() {
				if name != "read_memory" && seen[name] {
					t.Fatal("unselected Memory operation exposed", name)
				}
			}
			if seen[readContextHistoryToolName] {
				t.Fatal("history exposed for none")
			}
		})
	}
}
