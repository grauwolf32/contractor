package controlplane

import (
	"context"
	"fmt"
	"slices"

	"github.com/grauwolf32/contractor/internal/agentprincipal"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
)

// candidateEdges resolves every compatible binding and candidate pair outside
// the Registry lock, sharing the attempt's observations, and returns the edges
// with the Runtime configuration resolved for each. The returned resolutions
// may share memory with the attempt cache and must not be mutated.
func (a *PlacementAllocator) candidateEdges(
	ctx context.Context,
	request ReservationRequest,
	candidates []AgentSnapshot,
	attempt *placementAttemptCache,
) ([]CandidateEdge, map[string]runtimeconfig.ResolvedRuntimeConfig, bool, error) {
	candidates = matchingLocationCandidates(request.RequiredPlacementLabels, candidates)
	capacity := 0
	for _, candidate := range candidates {
		capacity += candidate.Registration.AllocationSlots
	}
	if len(request.Bindings) > capacity {
		return []CandidateEdge{}, nil, false, nil
	}
	toolCapabilities := make([]toolCapabilityIndex, len(candidates))
	for index, candidate := range candidates {
		toolCapabilities[index] = indexToolCapabilities(candidate.Registration.SupportedToolsets)
	}
	optimistic := make(map[string]runtimeconfig.ResolvedRuntimeConfig)
	lookups := placementCredentialLookups{
		llm: a.llmCredentials, runtime: a.runtimeCredentials,
		llmCache: attempt.llmCredentials, runtimeCache: attempt.runtimeCredentials,
	}
	edges := make([]CandidateEdge, 0, len(request.Bindings)*len(candidates))
	configurationRejected := false
	for _, binding := range request.Bindings {
		rejected, resolvedConfiguration := false, false
		toolAdapters, err := resolved.RequiredRuntimeAdaptersForTemplate(binding.AgentTemplate)
		if err != nil {
			return nil, nil, false, fmt.Errorf("%w: AgentTemplate infrastructure requirements are invalid", ErrInvalidRequest)
		}
		for candidateIndex, candidate := range candidates {
			if !isBindingCompatibleWithTools(candidate.Registration, binding, toolCapabilities[candidateIndex]) {
				continue
			}
			runtimeConfig, err := a.resolveAttemptCandidate(ctx, request, binding, candidate.Principal, lookups, attempt)
			if err != nil {
				if contextError := ctx.Err(); contextError != nil {
					return nil, nil, false, contextError
				}
				if candidateResolutionUnavailable(err) {
					rejected = true
					attempt.hasConfigurationRejection = true
					continue
				}
				return nil, nil, false, err
			}
			// A valid configuration on a candidate missing an adapter still
			// means capacity can appear; it is not an all-candidate rejection.
			resolvedConfiguration = true
			if !containsRuntimeAdapters(candidate.Registration.SupportedRuntimeAdapters, runtimeConfig.RequiredRuntimeAdapters) || !containsRuntimeAdapters(candidate.Registration.SupportedRuntimeAdapters, request.additionalAdapters) {
				continue
			}
			if !containsRuntimeAdapters(runtimeConfig.RequiredRuntimeAdapters, toolAdapters) {
				continue
			}
			key := placementResolutionKey(binding.LogicalAgentName, candidate.Registration.InstanceID)
			optimistic[key] = runtimeConfig
			requiredAdapters := append(slices.Clone(runtimeConfig.RequiredRuntimeAdapters), request.additionalAdapters...)
			slices.Sort(requiredAdapters)
			requiredAdapters = slices.Compact(requiredAdapters)
			edges = append(edges, CandidateEdge{
				LogicalAgentName: binding.LogicalAgentName, RuntimeAgentID: candidate.Principal.RuntimeAgentID,
				RuntimeAgentInstanceID:    candidate.Registration.InstanceID,
				RuntimeAgentLabelRevision: candidate.Principal.LabelRevision,
				RequiredRuntimeAdapters:   requiredAdapters,
			})
		}
		configurationRejected = configurationRejected || rejected && !resolvedConfiguration
	}
	return edges, optimistic, configurationRejected, nil
}

// matchingLocationCandidates filters immutable declarations before candidate
// configuration reads. A wrong-location principal cannot become eligible through
// a mutable RuntimeConfig-label refresh, so capacity retries never query it.
func matchingLocationCandidates(required []string, candidates []AgentSnapshot) []AgentSnapshot {
	if len(required) == 0 {
		return candidates
	}
	matching := make([]AgentSnapshot, 0, len(candidates))
	for _, candidate := range candidates {
		if contracts.PlacementLabelsMatch(required, candidate.Registration.PlacementLabels) {
			matching = append(matching, candidate)
		}
	}
	return matching
}

func (a *PlacementAllocator) refreshCandidatePrincipals(ctx context.Context, candidates []AgentSnapshot, attempt *placementAttemptCache) (bool, error) {
	repository := agentprincipal.NewRepository(a.pool)
	changed := false
	// Reuse the per-attempt seen set across idle and busy passes. The
	// transaction still locks and checks the selected principals afresh.
	for batch := range slices.Chunk(candidates, pagelimit.MaxRows) {
		ids := make([]string, 0, len(batch))
		principals := make([]AuthenticatedPrincipal, 0, len(batch))
		for _, candidate := range batch {
			id := candidate.Principal.RuntimeAgentID
			if !attempt.refreshedPrincipals[id] {
				attempt.refreshedPrincipals[id] = true
				ids = append(ids, id)
				principals = append(principals, candidate.Principal)
			}
		}
		if len(ids) == 0 {
			continue
		}
		current, err := repository.GetMany(ctx, ids)
		if err != nil {
			return false, err
		}
		for _, previous := range principals {
			id := previous.RuntimeAgentID
			row, ok := current[id]
			if !ok {
				changed = a.registry.MarkPrincipalMissing(id) || changed
				continue
			}
			principal := AuthenticatedPrincipal{RuntimeAgentID: id, Labels: row.Labels, LabelRevision: row.LabelRevision}
			if equalAuthenticatedPrincipal(previous, principal) {
				continue
			}
			if err := a.registry.ApplyPrincipalLabels(principal); err != nil {
				return false, err
			}
			changed = true
		}
	}
	return changed, nil
}

// waitingStageCapacity distinguishes a rejected configuration from unavailable
// slots before computing an advisory model Stage hold. Busy live alternatives
// count here, so one idle rejected candidate cannot fail a valid queued Run.
// The attempt cache bounds repeated configuration and principal reads.
func (a *PlacementAllocator) waitingStageCapacity(
	ctx context.Context,
	request ReservationRequest,
	attempt *placementAttemptCache,
) error {
	if request.RuntimeConfig == nil {
		return ErrInsufficientCapacity
	}
	candidates := a.registry.liveCandidates()
	edges, _, rejected, err := a.candidateEdges(ctx, request, candidates, attempt)
	if err != nil {
		return err
	}
	if rejected {
		// Busy principals were not refreshed by the placement pass. A stale
		// rejected label must not hide a newly authorized busy alternative.
		changed, err := a.refreshCandidatePrincipals(ctx, matchingLocationCandidates(request.RequiredPlacementLabels, candidates), attempt)
		if err != nil {
			return err
		}
		if changed {
			attempt.discardMutable()
			return ErrInsufficientCapacity
		}
		return ErrConfigurationRejected
	}
	if !request.ModelFree {
		_ = a.registry.holdForModelStage(request, edges)
	}
	return ErrInsufficientCapacity
}

func placementResolutionKey(logicalAgentName, instanceID string) string {
	return logicalAgentName + "\x00" + instanceID
}
