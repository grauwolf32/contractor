package controlplane

import (
	"fmt"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"reflect"
	"testing"
)

func TestMatchingAllSmallCandidateGraphs(t *testing.T) {
	for bindings := 0; bindings <= 3; bindings++ {
		for agents := 0; agents <= 3; agents++ {
			for mask := 0; mask < 1<<(bindings*agents); mask++ {
				graph := make([][]int, bindings)
				for b := range bindings {
					for a := range agents {
						if mask&(1<<(b*agents+a)) != 0 {
							graph[b] = append(graph[b], a)
						}
					}
				}
				want := bruteCompleteAssignment(graph, 0, 0)
				assignment, ok := matchCapabilityCandidates(graph, agents)
				if ok != want {
					t.Fatalf("graph %v: complete=%t, want %t", graph, ok, want)
				}
				used := map[int]bool{}
				for b, a := range assignment {
					edge := false
					for _, candidate := range graph[b] {
						if candidate == a {
							edge = true
						}
					}
					if !edge || used[a] {
						t.Fatalf("invalid assignment %v for %v", assignment, graph)
					}
					used[a] = true
				}
			}
		}
	}
}
func bruteCompleteAssignment(graph [][]int, binding int, used uint) bool {
	if binding == len(graph) {
		return true
	}
	for _, agent := range graph[binding] {
		if used&(1<<agent) == 0 && bruteCompleteAssignment(graph, binding+1, used|1<<agent) {
			return true
		}
	}
	return false
}
func TestMatchingStableAugmentationAndReadOnlyGraph(t *testing.T) {
	graph := [][]int{{0, 1}, {0}}
	for range 3 {
		got, ok := matchCapabilityCandidates(graph, 2)
		if !ok || !reflect.DeepEqual(got, []int{1, 0}) {
			t.Fatalf("assignment=%v complete=%t", got, ok)
		}
		if !reflect.DeepEqual(graph, [][]int{{0, 1}, {0}}) {
			t.Fatal("matching mutated graph")
		}
	}
}

func TestCapabilityIndexRetainsExactDetachedTools(t *testing.T) {
	registration := testRegistration("indexed-agent")
	index := indexToolCapabilities(registration.SupportedToolsets)
	binding := testBinding(t, "worker", "worker", testTemplate(t))
	registration.SupportedToolsets[0].Tools[0] = "caller-changed"
	fresh := testRegistration("indexed-agent")
	if !isBindingCompatibleWithTools(fresh, binding, index) {
		t.Fatal("index shared registration tool memory")
	}
	binding.AgentTemplate.Toolsets[0].Tools = append(binding.AgentTemplate.Toolsets[0].Tools, "unsupported_tool")
	if isBindingCompatibleWithTools(fresh, binding, index) {
		t.Fatal("index widened the exact selected tool set")
	}
}

// Compare repeated compatibility checks with the immutable registration index;
// the graph subtest includes complete matching for 32 bindings and 256 slots.
func BenchmarkCapabilityMatching(b *testing.B) {
	template := testTemplate(b)
	binding := BindingRequirement{LogicalAgentName: "worker", Namespace: "worker", AgentTemplate: template}
	for _, toolsets := range []int{1, 16} {
		registration := testRegistration("benchmark-agent")
		for extra := 1; extra < toolsets; extra++ {
			capability := control.ToolsetCapability{Ref: fmt.Sprintf("extra%d@1", extra)}
			for tool := range 32 {
				capability.Tools = append(capability.Tools, fmt.Sprintf("tool%d", tool))
			}
			registration.SupportedToolsets = append(registration.SupportedToolsets, capability)
		}
		index := indexToolCapabilities(registration.SupportedToolsets)
		b.Run(fmt.Sprintf("toolsets%d/rebuild", toolsets), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if !isBindingCompatible(registration, binding) {
					b.Fatal("incompatible fixture")
				}
			}
		})
		b.Run(fmt.Sprintf("toolsets%d/indexed", toolsets), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if !isBindingCompatibleWithTools(registration, binding, index) {
					b.Fatal("incompatible fixture")
				}
			}
		})
	}
	bindings := make([]BindingRequirement, 32)
	for i := range bindings {
		bindings[i] = binding
	}
	for _, slots := range []int{1, 8} {
		name := "graph32x256"
		if slots > 1 {
			name += "-eight-slots"
		}
		b.Run(name, func(b *testing.B) {
			agents := make([]*agentEntry, 0, 256)
			for i := range 256 / slots {
				registration := testRegistration(fmt.Sprintf("benchmark-agent-%d", i))
				registration.AllocationSlots = slots
				entry := &agentEntry{registration: registration, toolCapabilities: indexToolCapabilities(registration.SupportedToolsets)}
				for range slots {
					agents = append(agents, entry)
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, ok := completeCapabilityAssignmentWithEdges(agents, bindings, nil); !ok {
					b.Fatal("incomplete assignment")
				}
			}
		})
	}
}

func TestCapabilityMatchingSharedSlots(t *testing.T) {
	agent := func(id string, slots int) *agentEntry {
		registration := testRegistration(id)
		registration.AllocationSlots = slots
		return &agentEntry{registration: registration, principal: testPrincipal("1"), toolCapabilities: indexToolCapabilities(registration.SupportedToolsets)}
	}
	first, stale, last := agent("first", 8), agent("stale", 2), agent("last", 1)
	// Placement has only three free slots on the first instance. The middle
	// instance is live but its candidate edge has a stale revision.
	available := []*agentEntry{first, first, first, stale, stale, last}
	bindings := slotRequest(t, "shared", 4).Bindings
	var edges []CandidateEdge
	for i, binding := range bindings {
		for _, entry := range []*agentEntry{first, stale, last} {
			if i > 0 && entry == last {
				continue
			}
			edges = append(edges, CandidateEdge{LogicalAgentName: binding.LogicalAgentName, RuntimeAgentID: entry.principal.RuntimeAgentID,
				RuntimeAgentInstanceID: entry.registration.InstanceID, RuntimeAgentLabelRevision: entry.principal.LabelRevision})
		}
	}
	stale.principal.LabelRevision++
	got, ok := buildCapabilityCandidates(available, bindings, edges)
	want := [][]int{{0, 1, 2, 5}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2}}
	if !ok || !reflect.DeepEqual(got, want) {
		t.Fatalf("candidates %v, want %v", got, want)
	}
	selected, ok := completeCapabilityAssignmentWithEdges(available, bindings, edges)
	if !ok || !reflect.DeepEqual(selected, []*agentEntry{last, first, first, first}) {
		t.Fatal("failed to reassign the flexible binding to the last slot")
	}
}

func TestCapabilityMatchingPlacesThirtyTwoBindingsAcrossFleet(t *testing.T) {
	registry := newTestRegistry(t, newTestClock())
	for index := range 256 {
		registerReady(t, registry, fmt.Sprintf("fleet-%03d", index))
	}
	template := testTemplate(t)
	request := ReservationRequest{RunID: "run-fleet", StageExecutionID: "stage-fleet"}
	for index := range 32 {
		name := fmt.Sprintf("worker-%02d", index)
		request.Bindings = append(request.Bindings, testBinding(t, name, name, template))
	}
	reservations, err := registry.ReserveAll(request)
	if err != nil || len(reservations) != 32 {
		t.Fatalf("fleet matching: count=%d err=%v", len(reservations), err)
	}
	instances := map[string]bool{}
	for _, reservation := range reservations {
		if instances[reservation.Grant.RuntimeInstanceID] {
			t.Fatal("matching reused a slot")
		}
		instances[reservation.Grant.RuntimeInstanceID] = true
	}
}

func TestSparseMatchingReusesSearchBuffers(t *testing.T) {
	const n = 1000
	edges := make([][]int, n)
	for i := range edges {
		edges[i] = []int{i}
	}
	allocations := testing.AllocsPerRun(5, func() {
		assigned, ok := matchCapabilityCandidates(edges, n)
		if !ok || len(assigned) != n || assigned[n-1] != n-1 {
			t.Fatal("incomplete assignment")
		}
	})
	if allocations > 8 {
		t.Fatalf("allocated %.0f times for a sparse graph", allocations)
	}
}
