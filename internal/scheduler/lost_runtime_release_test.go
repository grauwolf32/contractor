package scheduler

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane/controlplanetest"

	"github.com/grauwolf32/contractor/internal/contracts/control"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// Terminal recovery uses the real Registry and batch controller while the
// Scheduler store retains the durable release markers for this test.
type lostRuntimeReleaseAllocator struct {
	Allocator
	registry *controlplane.InMemoryRegistry
}

type unavailableReleaseRuntime struct {
	deferredLeaseRuntime
	releaseCalls int
}

func (r *unavailableReleaseRuntime) Release(context.Context, controlplane.Reservation) error {
	r.releaseCalls++
	return errors.New("Runtime unavailable")
}

func (a lostRuntimeReleaseAllocator) GetGrant(allocationID string) (controlplane.AllocationGrant, error) {
	return a.registry.GetGrant(allocationID)
}

func (a lostRuntimeReleaseAllocator) GetReservation(allocationID string) (controlplane.Reservation, error) {
	return a.registry.GetReservation(allocationID)
}

// registerTerminalReleaseGrant reserves the harness Stage's single Agent on a
// real Registry and records the matching durable allocation row, as placement
// does before a Stage can reach terminal release.
func registerTerminalReleaseGrant(
	t *testing.T,
	h *schedulerHarness,
	execution runstore.StageExecution,
	options controlplane.RegistryOptions,
) (*controlplane.InMemoryRegistry, controlplane.Reservation) {
	t.Helper()
	registry, err := controlplane.NewRegistry(options)
	if err != nil {
		t.Fatal(err)
	}
	registration := control.AgentRegistration{AllocationSlots: 1, Allocations: []control.ObservedAllocation{},
		APIVersion: contracts.APIVersion, InstanceID: "unreachable-runtime", SoftwareVersion: "0.1.0",
		StartedAt: options.Now(), ControlURL: "https://unreachable.example:9443", A2AURL: "https://unreachable.example:9444",
		SupportedRuntimeAdapters: []runtimesettings.RuntimeAdapterRef{},
		SupportedRuntimes:        []string{"adk@1"},
		SupportedToolsets: []control.ToolsetCapability{{
			Ref: "run-artifacts@1", Tools: []string{"list_artifacts", "read_artifact", "write_artifact"},
		}},
		SupportedSandboxProfiles: []string{"local-workdir@1"}, ObservedState: control.AgentIdle,
	}
	sum := sha256.Sum256([]byte("lost-runtime-release\x00" + registration.InstanceID))
	principal := controlplane.AuthenticatedPrincipal{
		RuntimeAgentID: hex.EncodeToString(sum[:]), Labels: []string{}, LabelRevision: 1,
	}
	if _, err := registry.RegisterAuthenticated(principal, registration); err != nil {
		t.Fatal(err)
	}
	for sequence := uint64(1); sequence <= 2; sequence++ {
		if _, err := registry.HeartbeatAuthenticated(principal.RuntimeAgentID, control.AgentHeartbeat{Allocations: []control.ObservedAllocation{},
			APIVersion: contracts.APIVersion, InstanceID: registration.InstanceID,
			HeartbeatSeq: sequence, EchoedAckSeq: sequence - 1, ObservedState: control.AgentIdle,
		}); err != nil {
			t.Fatal(err)
		}
	}
	stage := h.workflow.Stages[h.workflow.EntryStage]
	binding := stage.Agents["builder"]
	reservations, err := controlplanetest.Reserve(registry, controlplane.ReservationRequest{
		RunID: execution.RunID, StageExecutionID: execution.StageExecutionID,
		Bindings: []controlplane.BindingRequirement{{
			LogicalAgentName: "builder", Namespace: binding.Namespace,
			WorkerSessionMode: stage.Session, AgentTemplate: binding.Template,
			ContextManagement: contracts.EffectiveContextManagement(binding.ContextManagement, binding.Template),
			ResolvedSkills:    []contracts.ResolvedSkill{},
			ExecutionConfig:   allocationExecutionConfig(stage.ExecutionConfig.Agents["builder"]),
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	reservation := reservations[0]
	h.store.allocations = []runstore.StageAllocation{{
		AllocationID: reservation.Grant.AllocationID, StageExecutionID: execution.StageExecutionID,
		LogicalAgentName: reservation.Grant.LogicalAgentName, Namespace: reservation.Grant.Namespace,
		RuntimeAgentInstanceID: reservation.Grant.RuntimeInstanceID,
		AgentTemplateRef:       reservation.AgentTemplate.Ref, WorkerRuntimeRef: reservation.AgentTemplate.Runtime,
	}}
	return registry, reservation
}

func TestTerminalReleaseRecoveryMarksExpiredUnreachableRuntimeReleased(t *testing.T) {
	h := newSchedulerHarness(t)
	execution := h.persistedExecution(t, runstore.StageSucceeded)
	h.store.stages = []runstore.StageExecution{execution}
	h.store.run.State = runstore.RunSucceeded
	now := h.clock.now
	var elapsed time.Duration
	registry, reservation := registerTerminalReleaseGrant(t, h, execution, controlplane.RegistryOptions{
		Now:          func() time.Time { return now },
		MonotonicNow: func() time.Duration { return elapsed },
	})
	runtime := &unavailableReleaseRuntime{}
	batch, err := controlplane.NewRuntimeBatchController(runtime, registry, testRuntimeBatchOptions())
	if err != nil {
		t.Fatal(err)
	}
	h.scheduler.allocator = lostRuntimeReleaseAllocator{Allocator: h.allocator, registry: registry}
	h.scheduler.workers = batch
	now = now.Add(61 * time.Second)
	elapsed += 61 * time.Second

	worked, err := h.scheduler.recoverTerminalRelease(context.Background())
	if !worked || err != nil {
		t.Fatalf("lost Runtime terminal release recovery = (%t, %v)", worked, err)
	}
	if _, err := registry.GetGrant(reservation.Grant.AllocationID); !errors.Is(err, controlplane.ErrAllocationNotFound) {
		t.Fatalf("lost Runtime grant after recovery = %v", err)
	}
	if runtime.releaseCalls != 1 || h.store.allocations[0].ReleaseAttemptedAt == nil ||
		h.store.allocations[0].ReleaseCompletedAt == nil {
		t.Fatalf("durable release markers = %+v", h.store.allocations[0])
	}
	attempted := *h.store.allocations[0].ReleaseAttemptedAt
	worked, err = h.scheduler.recoverTerminalRelease(context.Background())
	if worked || err != nil || runtime.releaseCalls != 1 || !h.store.allocations[0].ReleaseAttemptedAt.Equal(attempted) {
		t.Fatalf("repeated terminal release after completion = (%t, %v), allocation=%+v", worked, err, h.store.allocations[0])
	}
}
