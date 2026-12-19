package controlplane

import (
	"slices"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/control"
)

// toolCapabilityIndex is detached from registration and never modified after
// construction. Registry entries keep it for their immutable process lifetime;
// optimistic placement builds one per candidate outside the Registry mutex.
type toolCapabilityIndex map[string]toolCapability

type toolCapability struct {
	tools               map[string]struct{}
	allocationDiscovery bool
}

func indexToolCapabilities(toolsets []control.ToolsetCapability) toolCapabilityIndex {
	result := make(toolCapabilityIndex, len(toolsets))
	for _, capability := range toolsets {
		tools := make(map[string]struct{}, len(capability.Tools))
		for _, tool := range capability.Tools {
			tools[tool] = struct{}{}
		}
		result[capability.Ref] = toolCapability{tools: tools, allocationDiscovery: capability.AllocationDiscovery}
	}
	return result
}

// completeCapabilityAssignmentWithEdges finds a complete injective
// binding-to-slot assignment over two already stable-ordered collections. Each
// augmentation uses an explicit queue and parent edges so request-controlled
// binding depth never becomes call-stack depth. It does not mutate Runtime
// Agent entries.
func completeCapabilityAssignmentWithEdges(
	available []*agentEntry,
	bindings []BindingRequirement,
	edges []CandidateEdge,
) ([]*agentEntry, bool) {
	if len(bindings) > len(available) {
		return nil, false
	}
	candidates, complete := buildCapabilityCandidates(available, bindings, edges)
	if !complete {
		return nil, false
	}
	bindingToAgent, complete := matchCapabilityCandidates(candidates, len(available))
	if !complete {
		return nil, false
	}
	selected := make([]*agentEntry, len(bindings))
	for bindingIndex, agentIndex := range bindingToAgent {
		if agentIndex < 0 {
			return nil, false
		}
		selected[bindingIndex] = available[agentIndex]
	}
	return selected, true
}

type candidateEdgeKey struct{ logicalAgentName, runtimeAgentInstanceID string }

func buildCapabilityCandidates(available []*agentEntry, bindings []BindingRequirement, edges []CandidateEdge) ([][]int, bool) {
	return capabilityCandidates(available, bindings, edges, (*agentEntry).imageReady)
}

func capabilityCandidates(available []*agentEntry, bindings []BindingRequirement, edges []CandidateEdge, accept func(*agentEntry, BindingRequirement) bool) ([][]int, bool) {
	edgeSet := make(map[candidateEdgeKey]CandidateEdge, len(edges))
	for _, edge := range edges {
		edgeSet[candidateEdgeKey{edge.LogicalAgentName, edge.RuntimeAgentInstanceID}] = edge
	}
	candidates := make([][]int, len(bindings))
	for bindingIndex, binding := range bindings {
		// Both placement and model holds group an instance's slots together.
		// Compatibility is per instance, but matching needs every slot index.
		for next := 0; next < len(available); {
			first, entry := next, available[next]
			next++
			for next < len(available) && available[next] == entry {
				next++
			}
			if !isBindingCompatibleWithTools(entry.registration, binding, entry.toolCapabilities) {
				continue
			}
			if edges != nil {
				edge, ok := edgeSet[candidateEdgeKey{binding.LogicalAgentName, entry.registration.InstanceID}]
				if !ok || edge.RuntimeAgentID != entry.principal.RuntimeAgentID ||
					edge.RuntimeAgentLabelRevision != entry.principal.LabelRevision ||
					!containsRuntimeAdapters(entry.registration.SupportedRuntimeAdapters, edge.RequiredRuntimeAdapters) {
					continue
				}
			}
			if !accept(entry, binding) {
				continue
			}
			for slot := first; slot < next; slot++ {
				candidates[bindingIndex] = append(candidates[bindingIndex], slot)
			}
		}
		if len(candidates[bindingIndex]) == 0 {
			return nil, false
		}
	}
	return candidates, true
}

// matchCapabilityCandidates only reads the stable candidate graph. Registry
// reservation checks and mutations remain with the caller under its lock.
func matchCapabilityCandidates(candidates [][]int, agentCount int) ([]int, bool) {
	bindingToAgent := integersFilled(len(candidates), -1)
	agentToBinding := integersFilled(agentCount, -1)
	// A matched binding occupies exactly one slot. Visiting that slot once
	// also enqueues its owner at most once, so no second visited set is needed.
	seen := make([]int, agentCount)
	parents := make([]int, agentCount)
	queue := make([]int, 0, len(candidates))
	for root := range candidates {
		queue = append(queue[:0], root)
		free := -1
	search:
		for i := 0; i < len(queue); i++ {
			binding := queue[i]
			for _, slot := range candidates[binding] {
				if seen[slot] == root+1 {
					continue
				}
				seen[slot], parents[slot] = root+1, binding
				owner := agentToBinding[slot]
				if owner < 0 {
					free = slot
					break search
				}
				queue = append(queue, owner)
			}
		}
		if free < 0 {
			return nil, false
		}
		applyAugmentingPath(bindingToAgent, agentToBinding, parents, free)
	}
	return bindingToAgent, true
}

func applyAugmentingPath(bindingToAgent, agentToBinding, parents []int, freeAgent int) {
	for currentAgent := freeAgent; currentAgent != -1; {
		currentBinding := parents[currentAgent]
		previousAgent := bindingToAgent[currentBinding]
		bindingToAgent[currentBinding] = currentAgent
		agentToBinding[currentAgent] = currentBinding
		currentAgent = previousAgent
	}
}

func integersFilled(length int, value int) []int {
	result := make([]int, length)
	for index := range result {
		result[index] = value
	}
	return result
}

func isBindingCompatible(registration control.AgentRegistration, binding BindingRequirement) bool {
	return isBindingCompatibleWithTools(registration, binding, indexToolCapabilities(registration.SupportedToolsets))
}

func isBindingCompatibleWithTools(registration control.AgentRegistration, binding BindingRequirement, tools toolCapabilityIndex) bool {
	return resolved.ValidateWorkerCompletionSelection(binding.CompletionContract, binding.Namespace, binding.AgentTemplate, binding.ContextManagement) == nil &&
		contracts.SupportsWorkerCompletion(registration.Capabilities, binding.CompletionContract) &&
		tools.supports(registration, binding.AgentTemplate, binding.Workspace)
}

func (capabilities toolCapabilityIndex) supports(
	registration control.AgentRegistration,
	template contracts.ResolvedAgentTemplate,
	workspace *contracts.AllocationWorkspaceSpec,
) bool {
	if !resolved.SandboxWorkspaceCompatible(template, workspace, registration.WorkspaceCapabilities) {
		return false
	}
	runtime := template.Runtime.RuntimeID + "@" + template.Runtime.Version
	if !slices.Contains(registration.SupportedRuntimes, runtime) {
		return false
	}
	sandbox := template.SandboxProfile.SandboxProfileID + "@" + template.SandboxProfile.Version
	if !slices.Contains(registration.SupportedSandboxProfiles, sandbox) {
		return false
	}
	for _, selection := range template.Toolsets {
		ref := selection.Ref.ToolsetID + "@" + selection.Ref.Version
		tools, ok := capabilities[ref]
		if !ok {
			return false
		}
		if ref == contracts.MCPToolsetSelector {
			if !tools.allocationDiscovery || runtime != "adk@1" || contracts.ValidateMCPToolSelection(selection) != nil {
				return false
			}
			continue
		}
		if tools.allocationDiscovery {
			return false
		}
		for _, selected := range selection.Tools {
			if _, ok := tools.tools[selected]; !ok {
				return false
			}
		}
	}
	if workspace != nil && !supportsWorkspaceMode(registration.WorkspaceCapabilities, workspace.Mode) {
		return false
	}
	return true
}

func supportsWorkspaceMode(
	capabilities *contracts.WorkspaceCapabilities,
	mode contracts.WorkspaceMode,
) bool {
	if capabilities == nil {
		return false
	}
	for _, supported := range capabilities.Modes {
		if supported == mode {
			return true
		}
	}
	return false
}
