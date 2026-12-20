package controlplane

// Deep copies for the values the registry hands out. Every snapshot,
// reservation and grant leaves the registry detached from the entry it was
// read from, so a caller can never mutate registry state through a returned
// value while the lock is not held.

import (
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"github.com/grauwolf32/contractor/internal/helpers/clone"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
)

func clonePrincipal(source AuthenticatedPrincipal) AuthenticatedPrincipal {
	result := source
	result.Labels = append([]string{}, source.Labels...)
	return result
}

func cloneHeartbeatResponse(source control.HeartbeatResponse) control.HeartbeatResponse {
	result := source
	result.RequestedSandboxImages = append([]string(nil), source.RequestedSandboxImages...)
	result.AllocationActions = append([]control.AllocationAction{}, source.AllocationActions...)
	return result
}

func cloneReservation(source Reservation) Reservation {
	result := source
	result.Grant = cloneAllocationGrant(source.Grant)
	result.MemoryNamespace = clone.Pointer(source.MemoryNamespace)
	result.PlacementLabels = append([]string{}, source.PlacementLabels...)
	result.CompletionContract = contracts.CloneWorkerCompletionContract(source.CompletionContract)
	if source.CompletionCapabilities != nil {
		value := *source.CompletionCapabilities
		value.CompletionContracts = append([]string{}, value.CompletionContracts...)
		result.CompletionCapabilities = &value
	}
	result.AgentTemplate = source.AgentTemplate.Clone()
	result.ContextManagement = source.ContextManagement.Clone()
	result.ResolvedSkills = contracts.CloneResolvedSkills(source.ResolvedSkills)
	result.ExecutionConfig = cloneAllocationExecutionConfig(source.ExecutionConfig)
	result.ActionMenu = source.ActionMenu.Clone()
	result.PreparedDocument = source.PreparedDocument.Clone()
	result.Workspace = contracts.CloneAllocationWorkspaceSpec(source.Workspace)
	result.RunMetadataLabels = source.RunMetadataLabels.Clone()
	if source.PerformanceMetrics != nil {
		request := *source.PerformanceMetrics
		result.PerformanceMetrics = &request
	}
	if source.ResolvedRuntimeConfig != nil {
		runtimeConfig := source.ResolvedRuntimeConfig.Clone()
		result.ResolvedRuntimeConfig = &runtimeConfig
	}
	return result
}

func cloneAllocationGrant(source AllocationGrant) AllocationGrant {
	result := source
	result.AskHuman = source.AskHuman.Clone()
	result.Checkpoint = source.Checkpoint.Clone()
	result.SitemapPolicy = source.SitemapPolicy.Clone()
	result.AssistantTools = append([]string(nil), source.AssistantTools...)
	result.ReviewSummaryTools = append([]string(nil), source.ReviewSummaryTools...)
	result.FindingTools = append([]string(nil), source.FindingTools...)
	result.SitemapTools = append([]string(nil), source.SitemapTools...)
	result.ProjectArtifactReads = append([]ProjectArtifactReadTarget(nil), source.ProjectArtifactReads...)
	for i := range result.ProjectArtifactReads {
		result.ProjectArtifactReads[i].Operations = append([]string(nil), source.ProjectArtifactReads[i].Operations...)
	}
	return result
}

// reservationRuntimeSnapshot borrows populated slices for synchronous fingerprint
// encoding, preserving the empty-array representation without deep copying them.
func reservationRuntimeSnapshot(source *runtimeconfig.RunSnapshot) *runtimeconfig.RunSnapshot {
	if source == nil {
		return nil
	}
	result := *source
	if result.Labels == nil {
		result.Labels = []runtimeconfig.PinnedLabel{}
	}
	if result.LLMCredentialIDs == nil {
		result.LLMCredentialIDs = []string{}
	}
	if result.RuntimeCredentialIDs == nil {
		result.RuntimeCredentialIDs = []string{}
	}
	return &result
}
