package controlplane

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/control"
)

// A Run waits for one Stage at a time. Hold its deadline independently of
// the Runtime pins, which expire and can disappear on process replacement.
const maxImageDeadlines = maximumOperationsItems * control.MaxAllocationSlots

// Each assigned process advertises its pin only until the Run deadline.
type imageWaiter struct {
	pin   string
	until time.Duration
}

type SandboxImageFailure struct{ reason string }

func (f *SandboxImageFailure) Error() string { return "Sandbox environment unavailable: " + f.reason }

func (e *agentEntry) sandboxImage(b BindingRequirement) control.SandboxImage {
	for _, im := range e.sandboxImages {
		if b.SandboxEnvironment.Matches(im.Pin) {
			if im.State == "offline" {
				if b.AgentTemplate.SandboxProfile.SandboxProfileID == "podman-network" {
					im.State = "incompatible"
				} else {
					im.State = "ready"
				}
			}
			return im
		}
	}
	return control.SandboxImage{State: "denied"}
}

func (e *agentEntry) imageReady(b BindingRequirement) bool {
	return b.SandboxEnvironment.Ref == "" || e.sandboxImage(b).State == "ready"
}

func (e *agentEntry) requestedImages(now time.Duration) []string {
	var pins []string
	for _, w := range e.imageWaiters {
		if w.until > now {
			pins = append(pins, w.pin)
		}
	}
	slices.Sort(pins)
	return slices.Compact(pins)
}

func (a *PlacementAllocator) ForgetSandboxImages(run string) {
	r := a.registry
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, waiting := r.imageDeadlines[run]; !waiting {
		return
	}
	delete(r.imageDeadlines, run)
	for _, e := range r.agents {
		delete(e.imageWaiters, run)
	}
}

// Run the ordinary compatibility and label selection without installing any
// provisional reservations. Recheck all edges again during real placement.
func (a *PlacementAllocator) EnsureSandboxImages(ctx context.Context, req ReservationRequest) error {
	if _, err := a.registry.reservationsForRequest(req); !errors.Is(err, ErrAllocationNotFound) {
		return err
	}
	if a.additionalAdapterRequirements != nil {
		refs, err := a.additionalAdapterRequirements(ctx, req.RunID, req.StageExecutionID, req.Bindings)
		if err != nil {
			return err
		}
		req.additionalAdapters = refs
	}
	attempt := newPlacementAttemptCache()
	candidates := matchingLocationCandidates(req.RequiredPlacementLabels, a.registry.liveCandidates())
	if changed, err := a.refreshCandidatePrincipals(ctx, candidates, attempt); err != nil {
		return err
	} else if changed {
		return ErrInsufficientCapacity
	}
	edges, _, rejected, err := a.candidateEdges(ctx, req, candidates, attempt)
	if err != nil {
		return err
	}
	if rejected {
		return ErrConfigurationRejected
	}
	return a.registry.stageImages(req, edges)
}

func (r *InMemoryRegistry) stageImages(req ReservationRequest, edges []CandidateEdge) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := r.monotonicNow()
	until, waiting := r.imageDeadlines[req.RunID]
	if !waiting {
		until = now + 10*time.Minute
	} else if until <= now {
		return &SandboxImageFailure{"timeout"}
	}
	var available []*agentEntry
	for _, entry := range r.agents {
		r.expireEntry(entry, now)
		if isCapacityLive(entry, now) && contracts.PlacementLabelsMatch(req.RequiredPlacementLabels, entry.registration.PlacementLabels) {
			for range entry.registration.AllocationSlots {
				available = append(available, entry)
			}
		}
	}
	slices.SortFunc(available, func(a, b *agentEntry) int {
		return cmp.Or(cmp.Compare(a.orderKey, b.orderKey), cmp.Compare(a.registration.InstanceID, b.registration.InstanceID))
	})

	// Try complete assignments in preference order. Only use the last pass
	// to diagnose a rejection when placement would otherwise be possible.
	for level := 0; level <= imageRejected; level++ {
		allowed := func(entry *agentEntry, b BindingRequirement) bool {
			rank, _ := entry.imageRank(b)
			return rank <= level
		}
		candidates, ok := capabilityCandidates(available, req.Bindings, edges, allowed)
		if !ok {
			continue
		}
		indexes, ok := matchCapabilityCandidates(candidates, len(available))
		if !ok {
			continue
		}
		pending := map[*agentEntry]string{}
		for i, index := range indexes {
			entry := available[index]
			rank, im := entry.imageRank(req.Bindings[i])
			switch rank {
			case imageRejected:
				return &SandboxImageFailure{im.State}
			case imageFetching, imageCold:
				pending[entry] = im.Pin
			}
		}
		return r.setImageDemand(req.RunID, now, until, pending)
	}
	return ErrInsufficientCapacity
}

const (
	imageReady = iota
	imageFetching
	imageCold
	imageRejected
)

func (e *agentEntry) imageRank(b BindingRequirement) (int, control.SandboxImage) {
	if b.SandboxEnvironment.Ref == "" {
		return imageReady, control.SandboxImage{}
	}
	im := e.sandboxImage(b)
	switch im.State {
	case "ready":
		return imageReady, im
	case "fetching":
		return imageFetching, im
	case "cold":
		return imageCold, im
	default:
		return imageRejected, im
	}
}

// Hold the Registry mutex across the entire check and publication. A Stage
// needing several processes must not start a partial set of transfers.
func (r *InMemoryRegistry) setImageDemand(run string, now, until time.Duration, pending map[*agentEntry]string) error {
	if _, waiting := r.imageDeadlines[run]; !waiting && len(pending) > 0 && len(r.imageDeadlines) >= maxImageDeadlines {
		return ErrInsufficientCapacity
	}
	for entry := range pending {
		for id, w := range entry.imageWaiters {
			if w.until <= now {
				delete(entry.imageWaiters, id)
			}
		}
		if _, ok := entry.imageWaiters[run]; !ok && len(entry.imageWaiters) >= control.MaxAllocationSlots {
			return ErrInsufficientCapacity
		}
	}
	for _, entry := range r.agents {
		pin, ok := pending[entry]
		if !ok {
			delete(entry.imageWaiters, run)
			continue
		}
		if entry.imageWaiters == nil {
			entry.imageWaiters = map[string]imageWaiter{}
		}
		entry.imageWaiters[run] = imageWaiter{pin: pin, until: until}
	}
	if len(pending) == 0 {
		delete(r.imageDeadlines, run)
		return nil
	}
	if r.imageDeadlines == nil {
		r.imageDeadlines = make(map[string]time.Duration)
	}
	r.imageDeadlines[run] = until
	return ErrInsufficientCapacity
}
