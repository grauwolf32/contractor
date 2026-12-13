package streamline

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestPostgresRuntimePlannerLostUsagePreservesKnownPrefix(t *testing.T) {
	for _, profile := range []string{"streamline", "router"} {
		for _, phase := range []string{"first", "main", "compaction"} {
			t.Run(profile+"/"+phase, func(t *testing.T) {
				pool := isolatedStreamlinePool(t, t.Context())
				store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
				createPreparingStreamlineStage(t, t.Context(), store)
				var factory *Factory
				invoker := runtimeInvokerFunc(func(ctx context.Context, _ string, handle contracts.WorkerHandle, _ contracts.StageContentRequest) (contracts.WorkerCompletion, error) {
					seq := 0
					op := func(name string, args any) contracts.PlannerOperationResult {
						t.Helper()
						seq++
						raw, err := json.Marshal(args)
						if err != nil {
							t.Fatal(err)
						}
						request := contracts.PlannerOperation{APIVersion: contracts.APIVersion, Sequence: seq, Name: name, Arguments: raw}
						reply, err := factory.ExecuteOperation(ctx, "stage-1", handle.AllocationID, request)
						if err != nil || reply.Failure != nil {
							t.Fatalf("%s: %+v %v", name, reply, err)
						}
						// The existing sequence receipt must not doublecharge calls or usage.
						replay, err := factory.ExecuteOperation(ctx, "stage-1", handle.AllocationID, request)
						if err != nil || string(replay.Result) != string(reply.Result) {
							t.Fatalf("replay: %+v %v", replay, err)
						}
						return reply
					}
					op("before_model", map[string]any{"retainedBytes": 0})
					if phase == "first" {
						return contracts.WorkerCompletion{}, context.Canceled
					}
					op("after_model", map[string]any{"usage": map[string]any{"inputTokens": 8, "outputTokens": 5, "cachedTokens": 0, "totalTokens": 16}, "calls": []string{}})
					if phase == "compaction" {
						op("before_compactor", map[string]any{"retainedBytes": 0, "inputBytes": 1000, "messages": 2})
					} else {
						op("before_model", map[string]any{"retainedBytes": 0})
					}
					// Transport ends without a model usage callback. Report remains complete,
					// but this call stays unavailable in the already owned direct phase view.
					return contracts.WorkerCompletion{}, context.Canceled
				})
				factory = runtimeTestFactory(t, profile, migrationBoundarySession(t, store), invoker)
				worker, err := factory.Create(compactionInvocation(profile))
				if err != nil {
					t.Fatal(err)
				}
				if _, err = worker.Run(t.Context()); err == nil {
					t.Fatal("lost runtime accepted")
				}
				report, _ := worker.(planner.ReportProvider).ExecutionReport()
				if phase == "first" {
					m := report.Metrics
					if m.ModelCalls == nil || *m.ModelCalls != 1 || m.InputTokens != nil || m.OutputTokens != nil || m.TotalTokens != nil {
						t.Fatalf("lost first call: %+v", m)
					}
					groups := m.TokenContribution().Groups
					if len(groups) != 1 || groups[0].Model == "" || !groups[0].Partial || groups[0].Input != nil || groups[0].Output != nil || groups[0].Total != nil {
						t.Fatalf("unmeasured spend: %+v", groups)
					}
					return
				}
				if *report.Metrics.TotalTokens != 16 || *report.Metrics.ModelCalls != 2 {
					t.Fatalf("known subtotal: %+v", report.Metrics)
				}
				phases := report.Metrics.ModelPhases
				if phases == nil || phases.Main.TokenUsageUnavailable+phases.Compaction.TokenUsageUnavailable != 1 {
					t.Fatalf("lost coverage: %+v", phases)
				}
				if phase == "compaction" && phases.Compaction.TokenUsageUnavailable != 1 {
					t.Fatalf("wrong pending phase: %+v", phases)
				}
			})
		}
	}
}
