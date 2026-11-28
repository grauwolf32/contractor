package streamline

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestWorkflowStageAllowanceReachesBothRuntimePlanners(t *testing.T) {
	for _, profile := range []plannerProfile{streamlineProfile, routerProfile} {
		t.Run(profile.ref, func(t *testing.T) {
			invocation := testInvocation("builder")
			invocation.Stage.Planner = resolved.PlannerRef{PlannerID: strings.TrimSuffix(profile.ref, "@1"), Version: "1"}
			invocation.Deadline = time.Now().Add(45 * time.Minute)
			called := false
			invoker := runtimeInvokerFunc(func(_ context.Context, _ string, _ contracts.WorkerHandle, request contracts.StageContentRequest) (contracts.WorkerCompletion, error) {
				called = true
				if !request.Deadline.Equal(invocation.Deadline) {
					t.Fatalf("explicit allowance capped by process default: got %v, want %v", request.Deadline, invocation.Deadline)
				}
				return contracts.WorkerCompletion{}, errors.New("injected terminal transport failure")
			})
			factory, err := newFactory(profile, newFakeSessions(), invoker, &fakeInspector{}, unavailableWorkerStateReader{}, nil, Limits{MaxWallTime: 30 * time.Minute})
			if err != nil {
				t.Fatal(err)
			}
			ordinary, err := factory.Create(invocation)
			if err != nil || ordinary.(*streamlinePlanner).limits.MaxWallTime != 30*time.Minute {
				t.Fatalf("omitted allowance lost process default: %v", err)
			}
			invocation.Stage.StageTimeoutSeconds = 3600
			instance, err := factory.Create(invocation)
			if err != nil || instance.(*streamlinePlanner).limits.MaxWallTime != time.Hour {
				t.Fatalf("explicit allowance was not selected: %v", err)
			}
			if _, err := instance.Run(t.Context()); err == nil || !called {
				t.Fatalf("Runtime invocation did not reach injected terminal failure: called=%v err=%v", called, err)
			}
		})
	}
}
