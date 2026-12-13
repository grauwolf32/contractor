package scheduler

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"testing/synctest"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/gatewayrecovery"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
)

func TestPlannerAdmissionMatchesBinding(t *testing.T) {
	for _, strategy := range []string{"streamline", "router"} {
		t.Run(strategy, func(t *testing.T) {
			h := newSchedulerHarness(t)
			run := h.store.run
			configureSummaryWorkflow(t, &h.workflow)
			stage := h.workflow.Stages[h.workflow.EntryStage]
			stage.ExecutionConfig = stage.On.Summarized.Escalate.ExecutionConfig.Effective
			stage.Planner = resolved.PlannerRef{PlannerID: strategy, Version: "1"}
			stage.On.Summarized = nil
			selection := stage.ExecutionConfig.Planner
			selection.CompactorModelPolicy = &contracts.ResolvedModelPolicy{Model: "checkpoint-only"}
			recovery, err := gatewayrecovery.New(gatewayrecovery.DefaultPolicy(), time.Minute, 5*time.Minute)
			if err != nil {
				t.Fatal(err)
			}
			h.scheduler.options.GatewayRecovery = recovery
			defer recovery.EndRun(run.RunID)
			for i, credential := range []string{"", "first", "first", "replacement"} {
				if credential != "" {
					selection.Credential = &llmgateway.LLMCredentialRef{CredentialID: credential}
				}
				rs := schedulerTestReservations(t, stage)
				var executor int
				for j := range rs {
					rs[j].Grant.AllocationID = fmt.Sprintf("allocation-%d", j)
					rs[j].Grant.StageExecutionID = "stage"
					if rs[j].AgentTemplate.Runtime.IsPlanner() {
						executor = j
					}
				}
				want := gatewayrecovery.Route{OwnerID: run.OwnerID, GatewayDigest: selection.LLMGateway.Ref.Digest, Model: selection.ModelPolicy.Model, CredentialID: credential}
				routes := reservationModelRoutes(run.OwnerID, rs[executor])
				if len(routes) != 1 || routes[0] != want {
					t.Fatalf("round %d: unexpected executor projection", i)
				}
				if raw := admissionModelRoutes(run.OwnerID, rs[executor:executor+1]); len(raw) != 1 || raw[0] != want {
					t.Fatal("expected one main Planner route before service deduplication")
				}
				allowed, err := h.scheduler.admitModelRoutes(t.Context(), run, "stage", rs)
				if err != nil || !allowed {
					t.Fatalf("admission %d: %v", i, err)
				}
				if i != 3 {
					continue
				}
				stale := want
				stale.CredentialID = "first"
				if err := recovery.Bind(t.Context(), "stale", run.RunID, "stage", stale, true); !errors.Is(err, gatewayrecovery.ErrUnavailable) {
					t.Fatalf("previous membership survived replacement: %v", err)
				}
				ctx, cancel := context.WithCancel(t.Context())
				cancel()
				if err := h.scheduler.bindModelRoutes(ctx, run, rs); !errors.Is(err, context.Canceled) {
					t.Fatalf("cancelled binding: %v", err)
				}
				for range 2 {
					if err := h.scheduler.bindModelRoutes(t.Context(), run, rs); err != nil {
						t.Fatal(err)
					}
				}
				recovery.Activate(run.RunID, "stage")
				for _, r := range rs {
					d, err := recovery.Update(t.Context(), r.Grant.AllocationID, gatewayrecovery.Request{Action: "acquire", Model: r.ResolvedRuntimeConfig.ModelPolicy.Model, RequestID: "request"})
					if err != nil || !d.Allowed {
						t.Fatalf("missing allocation membership: %v %v", d, err)
					}
				}
			}
		})
	}
}

func TestRouteProjectionSeparatesOwnerCredentialAndWorkerTransport(t *testing.T) {
	cfg := &runtimeconfig.ResolvedRuntimeConfig{ModelPolicy: contracts.ResolvedModelPolicy{Model: "alias"}, LLMCredential: &llmgateway.LLMCredentialRef{CredentialID: "one"}}
	r := controlplane.Reservation{ResolvedRuntimeConfig: cfg}
	first := reservationModelRoutes("owner", r)[0]
	if same := admissionModelRoutes("owner", []controlplane.Reservation{r, r}); len(same) != 2 || same[0] != same[1] {
		t.Fatal("shared route lost an allocation before admission")
	}
	if first.Key() == reservationModelRoutes("another", r)[0].Key() {
		t.Fatal("owners merged")
	}
	cfg.LLMCredential.CredentialID = "two"
	second := reservationModelRoutes("owner", r)[0]
	if first.Key() == second.Key() {
		t.Fatal("credentials merged")
	}
	cfg.HTTPProxy = &runtimeconfig.HTTPProxyConfig{Targets: []string{"llm-gateway"}}
	proxied := reservationModelRoutes("owner", r)[0]
	if proxied.TransportDigest == "" || proxied.Key() == second.Key() {
		t.Fatal("proxy ignored")
	}
	cfg.HTTPProxy.Targets = nil
	if reservationModelRoutes("owner", r)[0] != second {
		t.Fatal("unrelated transport changed the route")
	}
	cfg.ModelFree = true
	if len(reservationModelRoutes("owner", r)) != 0 {
		t.Fatal("model-free allocation acquired a route")
	}
}

// On one shared key, the lease follows the allocation that won the probe.
// Exercise both roles through Scheduler admission and replayed binding.
func TestSharedProbeKeepsAllocationTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		h := newSchedulerHarness(t)
		run := h.store.run
		configureSummaryWorkflow(t, &h.workflow)
		stage := h.workflow.Stages[h.workflow.EntryStage]
		stage.ExecutionConfig = stage.On.Summarized.Escalate.ExecutionConfig.Effective
		stage.Planner = *stage.On.Summarized.Escalate.Planner
		stage.On.Summarized = nil
		rs := schedulerTestReservations(t, stage)
		for i := range rs {
			rs[i].Grant.StageExecutionID = "stage"
			rs[i].Grant.AllocationID = "worker"
			if rs[i].AgentTemplate.Runtime.IsPlanner() {
				rs[i].Grant.AllocationID = "planner"
			}
			rs[i].ResolvedRuntimeConfig = rs[0].ResolvedRuntimeConfig
		}
		service, err := gatewayrecovery.New(gatewayrecovery.DefaultPolicy(), 3*time.Second, 11*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		defer service.EndRun(run.RunID)
		h.scheduler.options.GatewayRecovery = service
		if ok, err := h.scheduler.admitModelRoutes(t.Context(), run, "stage", rs); err != nil || !ok {
			t.Fatalf("admit=%v err=%v", ok, err)
		}
		for range 2 {
			if err := h.scheduler.bindModelRoutes(t.Context(), run, rs); err != nil {
				t.Fatal(err)
			}
		}
		service.Activate(run.RunID, "stage")
		update := func(id, request, action string) gatewayrecovery.Decision {
			t.Helper()
			decision, err := service.Update(t.Context(), id, gatewayrecovery.Request{
				Model: rs[0].ResolvedRuntimeConfig.ModelPolicy.Model, RequestID: request, Action: action, Code: "model_unavailable",
			})
			if err != nil {
				t.Fatal(err)
			}
			return decision
		}
		update("worker", "outage", "failed")
		time.Sleep(time.Second)
		if !update("planner", "first", "acquire").Allowed {
			t.Fatal("first probe denied")
		}
		if wait := update("worker", "other", "acquire"); wait.Allowed || wait.RetryAfterSeconds != 12 {
			t.Fatalf("Planner lease: %+v", wait)
		}
		time.Sleep(12 * time.Second)
		if !update("worker", "other", "acquire").Allowed {
			t.Fatal("replacement probe denied")
		}
		update("planner", "first", "succeeded")
		if wait := update("planner", "late", "acquire"); wait.Allowed || wait.RetryAfterSeconds != 4 {
			t.Fatalf("stale response changed Worker lease: %+v", wait)
		}
	})
}
