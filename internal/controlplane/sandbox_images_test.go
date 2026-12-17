package controlplane

import (
	"errors"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/control"
)

func TestPodmanSandboxImageWaitersPlacementAndReplay(t *testing.T) {
	clock := newTestClock()
	r := newTestRegistry(t, clock)
	a := &PlacementAllocator{registry: r}
	registration := testRegistration("runtime-two")
	registration.AllocationSlots = 2
	registration.SupportedSandboxProfiles = append(registration.SupportedSandboxProfiles, "podman@1", "podman-network@1")
	registration.WorkspaceCapabilities = &contracts.WorkspaceCapabilities{Storage: "local", Modes: []contracts.WorkspaceMode{"direct"}, Limits: contracts.WorkspaceLimits{MaxFiles: 100, MaxExpandedBytes: 1024, MaxManagedTextBytes: 1024, MaxFileBytes: 1024}}
	registerReadyWith(t, r, registration)
	env := resolved.SandboxEnvironment{Ref: "math@1", ARM64: "sha256:" + strings.Repeat("a", 64)}
	pin := "arm64@" + env.ARM64
	request := func(id string) ReservationRequest {
		req := slotRequest(t, "stage-"+id, 1)
		req.RunID = "run-" + id
		b := &req.Bindings[0]
		b.AgentTemplate.SandboxProfile = contracts.SandboxProfileRef{SandboxProfileID: "podman", Version: "1"}
		b.Workspace = &contracts.AllocationWorkspaceSpec{Mode: "direct", Sources: []contracts.AllocationWorkspaceSource{{Artifact: exactWorkspaceRef("source", "revision-1")}}}
		b.SandboxEnvironment = env
		return req
	}
	beat := func(seq uint64, state string, want ...string) {
		t.Helper()
		h := heartbeat(registration.InstanceID, seq, seq-1)
		h.SandboxImages = []control.SandboxImage{{Pin: pin, State: state}}
		result, err := r.Heartbeat(h)
		if err != nil || !slices.Equal(result.RequestedSandboxImages, want) {
			t.Fatalf("beat %d demand %v: %v", seq, result.RequestedSandboxImages, err)
		}
		if len(want) > 0 {
			result.RequestedSandboxImages[0] = "tampered"
		}
	}
	first, second := request("one"), request("two")
	var failure *SandboxImageFailure
	if err := r.stageImages(first, nil); !errors.As(err, &failure) || failure.reason != "denied" {
		t.Fatalf("unapproved: %v", err)
	}
	beat(3, "cold")
	for _, req := range []ReservationRequest{first, second, second} {
		if err := r.stageImages(req, nil); !errors.Is(err, ErrInsufficientCapacity) {
			t.Fatalf("wait: %v", err)
		}
		if _, err := r.ReserveAll(req); !errors.Is(err, ErrInsufficientCapacity) {
			t.Fatalf("premature allocation: %v", err)
		}
	}
	if len(r.allocations) != 0 {
		t.Fatal("cold demand reserved slots")
	}
	beat(4, "fetching", pin)
	a.ForgetSandboxImages(first.RunID)
	beat(5, "fetching", pin)
	a.ForgetSandboxImages(second.RunID)
	beat(5, "fetching", pin)
	beat(6, "fetching")
	for i := range 9 {
		req := first
		req.RunID = "wait-" + strconv.Itoa(i)
		if !errors.Is(r.stageImages(req, nil), ErrInsufficientCapacity) {
			t.Fatal("expected wait")
		}
	}
	entry := r.agents[registration.InstanceID]
	if len(r.imageDeadlines) != 8 || len(entry.imageWaiters) != 8 || len(entry.requestedImages(clock.MonotonicNow())) != 1 {
		t.Fatal("unbounded demand")
	}
	for seq := uint64(7); seq <= 66; seq++ {
		clock.Advance(10 * time.Second)
		if seq < 66 {
			beat(seq, "fetching", pin)
		} else {
			beat(seq, "fetching")
		}
	}
	// Reuse expired heartbeat slots before the original Run is reclaimed.
	newcomer := request("newcomer")
	if err := r.stageImages(newcomer, nil); !errors.Is(err, ErrInsufficientCapacity) || len(entry.imageWaiters) != 1 {
		t.Fatalf("reclaim expired demand: %v, %d pins", err, len(entry.imageWaiters))
	}
	expired := first
	expired.RunID = "wait-0"
	if err := r.stageImages(expired, nil); !errors.As(err, &failure) || failure.reason != "timeout" {
		t.Fatalf("timeout: %v", err)
	}
	a.ForgetSandboxImages(newcomer.RunID)
	if _, ok := r.imageDeadlines[newcomer.RunID]; ok || len(entry.imageWaiters) != 0 {
		t.Fatal("cancellation retained demand")
	}
	beat(67, "storage")
	if err := r.stageImages(first, nil); !errors.As(err, &failure) || failure.reason != "storage" {
		t.Fatalf("storage: %v", err)
	}
	beat(68, "offline")
	second.Bindings[0].AgentTemplate.SandboxProfile.SandboxProfileID = "podman-network"
	if err := r.stageImages(second, nil); !errors.As(err, &failure) || failure.reason != "incompatible" {
		t.Fatalf("network: %v", err)
	}
	if err := r.stageImages(first, nil); err != nil {
		t.Fatal(err)
	}
	placed, err := r.ReserveAll(first)
	if err != nil || len(placed) != 1 || placed[0].SandboxImage != pin {
		t.Fatalf("placement: %v", err)
	}
	if err := a.EnsureSandboxImages(t.Context(), first); err != nil {
		t.Fatal(err)
	}
	first.Bindings[0].SandboxEnvironment.ARM64 = "sha256:" + strings.Repeat("b", 64)
	if _, err := r.ReserveAll(first); !errors.Is(err, ErrReservationConflict) {
		t.Fatalf("changed replay: %v", err)
	}
}

func TestPodmanSandboxImageDeadlineCapacityAndRetirement(t *testing.T) {
	clock := newTestClock()
	r := newTestRegistry(t, clock)
	registration := testRegistration("leaving")
	registerReadyWith(t, r, registration)
	entry := r.agents[registration.InstanceID]
	r.imageDeadlines = make(map[string]time.Duration, maxImageDeadlines)
	for i := range maxImageDeadlines {
		r.imageDeadlines[strconv.Itoa(i)] = 10 * time.Minute
	}
	pending := map[*agentEntry]string{entry: "pin"}
	if err := r.setImageDemand("new", 0, 10*time.Minute, pending); !errors.Is(err, ErrInsufficientCapacity) || len(entry.imageWaiters) != 0 {
		t.Fatalf("full deadline inventory published a pin: %v", err)
	}
	a := &PlacementAllocator{registry: r}
	a.ForgetSandboxImages("0")
	if err := r.setImageDemand("new", 0, 10*time.Minute, pending); !errors.Is(err, ErrInsufficientCapacity) || len(entry.imageWaiters) != 1 {
		t.Fatalf("freed demand slot unavailable: %v", err)
	}
	clock.Advance(10 * time.Minute)
	r.expireAndRetireAgentsLocked(clock.MonotonicNow())
	if len(r.agents) != 0 {
		t.Fatal("expired process still present")
	}
	var failure *SandboxImageFailure
	if err := r.stageImages(ReservationRequest{RunID: "new"}, nil); !errors.As(err, &failure) || failure.reason != "timeout" {
		t.Fatalf("retirement lost the Run deadline: %v", err)
	}
}
