package control

// Runtime Agent heartbeats and the reconciliation actions answering them.
// Registration lives in registration.go.

import "github.com/grauwolf32/contractor/internal/contracts"

type AgentObservedState string

const (
	AgentIdle      AgentObservedState = "idle"
	AgentAllocated AgentObservedState = "allocated"
	AgentDraining  AgentObservedState = "draining"
	AgentFenced    AgentObservedState = "fenced"
)

type ReconciliationAction string

const (
	ActionContinue   ReconciliationAction = "continue"
	ActionDrain      ReconciliationAction = "drain"
	ActionRelease    ReconciliationAction = "release"
	ActionReregister ReconciliationAction = "reregister"
)

type ToolsetCapability struct {
	AllocationDiscovery bool     `json:"allocationDiscovery,omitempty"`
	Ref                 string   `json:"ref" strictjson:"required"`
	Tools               []string `json:"tools" strictjson:"required"`
}

type AgentHeartbeat struct {
	SandboxImages []SandboxImage       `json:"sandboxImages,omitempty"`
	APIVersion    string               `json:"apiVersion" strictjson:"required"`
	InstanceID    string               `json:"instanceId" strictjson:"required"`
	HeartbeatSeq  uint64               `json:"heartbeatSeq" strictjson:"required"`
	EchoedAckSeq  uint64               `json:"echoedAckSeq" strictjson:"required"`
	ObservedState AgentObservedState   `json:"observedState" strictjson:"required"`
	Allocations   []ObservedAllocation `json:"allocations" strictjson:"required"`
}

func (h AgentHeartbeat) Validate() error {
	if err := contracts.ValidateAPIVersion(h.APIVersion); err != nil {
		return err
	}
	if err := contracts.ValidateResourceID("instanceId", h.InstanceID); err != nil {
		return err
	}
	if h.HeartbeatSeq == 0 {
		return contracts.Invalidf("heartbeatSeq must be positive")
	}
	if h.SandboxImages != nil {
		pins := make([]string, len(h.SandboxImages))
		for i, v := range h.SandboxImages {
			pins[i] = v.Pin
			switch v.State {
			case "cold", "fetching", "ready", "offline", "storage", "registry", "timeout", "incompatible":
			default:
				return contracts.Invalidf("invalid sandbox image state")
			}
		}
		if !validSandboxPins(pins) {
			return contracts.Invalidf("invalid sandbox image inventory")
		}
	}
	return validateObservedAllocations(h.ObservedState, h.Allocations, MaxAllocationSlots)
}

const MaxAllocationSlots = 8

type ObservedAllocation struct {
	AllocationID  string             `json:"allocationId" strictjson:"required"`
	ObservedState AgentObservedState `json:"observedState" strictjson:"required"`
}

type AllocationAction struct {
	AllocationID string               `json:"allocationId" strictjson:"required"`
	Action       ReconciliationAction `json:"action" strictjson:"required"`
}

type HeartbeatResponse struct {
	RequestedSandboxImages []string             `json:"requestedSandboxImages,omitempty"`
	APIVersion             string               `json:"apiVersion" strictjson:"required"`
	AckSeq                 uint64               `json:"ackSeq" strictjson:"required"`
	Action                 ReconciliationAction `json:"action" strictjson:"required"`
	AllocationActions      []AllocationAction   `json:"allocationActions" strictjson:"required"`
}

func (r HeartbeatResponse) Validate() error {
	if err := contracts.ValidateAPIVersion(r.APIVersion); err != nil {
		return err
	}
	if r.AckSeq == 0 || (r.Action != ActionContinue && r.Action != ActionReregister) {
		return contracts.Invalidf("invalid Runtime heartbeat acknowledgement")
	}
	if r.RequestedSandboxImages != nil && (r.Action == ActionReregister || !validSandboxPins(r.RequestedSandboxImages)) {
		return contracts.Invalidf("invalid sandbox image request")
	}
	if r.AllocationActions == nil || len(r.AllocationActions) > 2*MaxAllocationSlots ||
		(r.Action == ActionReregister && len(r.AllocationActions) != 0) {
		return contracts.Invalidf("invalid allocation actions")
	}
	seen := make(map[string]struct{}, len(r.AllocationActions))
	for _, item := range r.AllocationActions {
		if err := contracts.ValidateResourceID("allocationId", item.AllocationID); err != nil {
			return err
		}
		if item.Action != ActionDrain && item.Action != ActionRelease {
			return contracts.Invalidf("invalid allocation action")
		}
		if _, duplicate := seen[item.AllocationID]; duplicate {
			return contracts.Invalidf("duplicate allocation action")
		}
		seen[item.AllocationID] = struct{}{}
	}
	return nil
}

// Runtime capability bounds of one registration. The Operations read model
// shows registrations through the same rules, and the shared cases in
// api/testdata/v1alpha1/runtime-capability-cases.json hold the private
// schemas, the public OpenAPI and the Runtime to them.
const (
	// MaxRuntimeCapabilityRefs bounds supportedRuntimes, supportedToolsets and
	// supportedSandboxProfiles, each.
	MaxRuntimeCapabilityRefs = 128
	// MaxRuntimeCapabilityRefLength bounds one capability ref.
	MaxRuntimeCapabilityRefLength = 256
	// MaxToolsetCapabilityTools bounds the tools of one Toolset capability.
	MaxToolsetCapabilityTools = 256
)

// ValidRuntimeCapabilityRef reports whether value is an exact
// <id>@<version> capability ref of at most MaxRuntimeCapabilityRefLength.
func ValidRuntimeCapabilityRef(value string) bool {
	return len(value) <= MaxRuntimeCapabilityRefLength && contracts.ValidSelector(value)
}

// ValidateToolsetCapability requires a valid capability ref and 1 to
// MaxToolsetCapabilityTools unique tool names in the shared name grammar
// (contracts.ValidName).
func ValidateToolsetCapability(ref string, tools []string, allocationDiscovery bool) error {
	if allocationDiscovery {
		if ref != contracts.MCPToolsetSelector || len(tools) != 0 || tools == nil {
			return contracts.Invalidf("allocation discovery requires mcp@1 and an explicit empty tool inventory")
		}
		return nil
	}
	if ref == contracts.MCPToolsetSelector {
		return contracts.Invalidf("mcp@1 requires explicit allocation discovery")
	}
	if !ValidRuntimeCapabilityRef(ref) {
		return contracts.Invalidf("supportedToolsets.ref must be an exact selector of at most %d characters", MaxRuntimeCapabilityRefLength)
	}
	if len(tools) == 0 || len(tools) > MaxToolsetCapabilityTools {
		return contracts.Invalidf("toolset capability %q must have 1 to %d tools", ref, MaxToolsetCapabilityTools)
	}
	seen := make(map[string]struct{}, len(tools))
	for _, tool := range tools {
		if !contracts.ValidName(tool) {
			return contracts.Invalidf("toolset capability %q has an invalid tool name", ref)
		}
		if _, exists := seen[tool]; exists {
			return contracts.Invalidf("duplicate tool %q in capability %q", tool, ref)
		}
		seen[tool] = struct{}{}
	}
	return nil
}

func validateCapabilities(runtimes []string, toolsets []ToolsetCapability, sandboxes []string) error {
	if len(runtimes) == 0 || len(sandboxes) == 0 {
		return contracts.Invalidf("supportedRuntimes and supportedSandboxProfiles must not be empty")
	}
	if len(runtimes) > MaxRuntimeCapabilityRefs || len(toolsets) > MaxRuntimeCapabilityRefs ||
		len(sandboxes) > MaxRuntimeCapabilityRefs {
		return contracts.Invalidf("Runtime capability collection exceeds its bound")
	}
	if err := validateCapabilityRefs("supportedRuntimes", "runtime", runtimes); err != nil {
		return err
	}
	if err := validateCapabilityRefs("supportedSandboxProfiles", "sandbox", sandboxes); err != nil {
		return err
	}
	seen := make(map[string]struct{}, len(toolsets))
	for _, capability := range toolsets {
		if err := ValidateToolsetCapability(capability.Ref, capability.Tools, capability.AllocationDiscovery); err != nil {
			return err
		}
		if _, exists := seen[capability.Ref]; exists {
			return contracts.Invalidf("duplicate toolset capability %q", capability.Ref)
		}
		seen[capability.Ref] = struct{}{}
	}
	return nil
}

func validateCapabilityRefs(field, kind string, values []string) error {
	seen := make(map[string]struct{}, len(values))
	for _, value := range values {
		if !ValidRuntimeCapabilityRef(value) {
			return contracts.Invalidf("%s must hold exact selectors of at most %d characters", field, MaxRuntimeCapabilityRefLength)
		}
		if _, exists := seen[value]; exists {
			return contracts.Invalidf("duplicate %s capability %q", kind, value)
		}
		seen[value] = struct{}{}
	}
	return nil
}

func validateObservedAllocations(state AgentObservedState, allocations []ObservedAllocation, capacity int) error {
	if capacity < 1 || capacity > MaxAllocationSlots || allocations == nil || len(allocations) > capacity {
		return contracts.Invalidf("invalid Runtime allocation capacity or observations")
	}
	switch state {
	case AgentIdle:
		if len(allocations) != 0 {
			return contracts.Invalidf("idle Runtime must not report allocations")
		}
	case AgentAllocated, AgentDraining:
		if len(allocations) == 0 {
			return contracts.Invalidf("allocated Runtime must report allocations")
		}
	case AgentFenced:
	default:
		return contracts.Invalidf("unknown observedState %q", state)
	}
	seen := make(map[string]struct{}, len(allocations))
	for _, item := range allocations {
		if err := contracts.ValidateResourceID("allocationId", item.AllocationID); err != nil {
			return err
		}
		if item.ObservedState != AgentAllocated && item.ObservedState != AgentDraining && item.ObservedState != AgentFenced {
			return contracts.Invalidf("invalid allocation observed state")
		}
		if _, duplicate := seen[item.AllocationID]; duplicate {
			return contracts.Invalidf("duplicate allocation observation")
		}
		seen[item.AllocationID] = struct{}{}
	}
	return nil
}
