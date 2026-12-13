package controlplane

import (
	"sync"
)

// MarkPrincipalMissing excludes an instance whose durable principal was
// deleted on another Server. A later authenticated registration may restore
// it only after reading a principal from the database.
func (r *InMemoryRegistry) MarkPrincipalMissing(runtimeAgentID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	changed := false
	for _, entry := range r.agents {
		if entry.principal.RuntimeAgentID != runtimeAgentID || entry.principalMissing {
			continue
		}
		entry.principalMissing = true
		r.recordOperationsChangeLocked(OperationsRuntimeAgent, entry.registration.InstanceID)
		changed = true
	}
	return changed
}

// BeginPrincipalDeletion establishes an in-memory exclusion point without
// running SQL under the Registry mutex. The returned release function must be
// called after the durable transaction finishes, successfully or otherwise.
func (r *InMemoryRegistry) BeginPrincipalDeletion(runtimeAgentID string) (func(), error) {
	if err := validateAuthenticatedPrincipal(AuthenticatedPrincipal{
		RuntimeAgentID: runtimeAgentID, Labels: []string{}, LabelRevision: 1,
	}); err != nil {
		return nil, err
	}
	r.mu.Lock()
	if _, exists := r.principalDeletions[runtimeAgentID]; exists {
		r.mu.Unlock()
		return nil, ErrRegistrationConflict
	}
	monotonicNow := r.monotonicNow()
	for _, entry := range r.agents {
		if entry.principal.RuntimeAgentID != runtimeAgentID {
			continue
		}
		r.expireEntry(entry, monotonicNow)
		if len(entry.allocationIDs) != 0 || principalInstanceIsLive(entry, monotonicNow) {
			r.mu.Unlock()
			return nil, ErrRegistrationConflict
		}
	}
	r.principalDeletions[runtimeAgentID] = struct{}{}
	r.mu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			r.mu.Lock()
			delete(r.principalDeletions, runtimeAgentID)
			r.mu.Unlock()
		})
	}, nil
}

// ApplyPrincipalLabels advances the process-local placement snapshot after a
// durable principal CAS. Active reservations retain their separately pinned
// Runtime configuration and label revision.
func (r *InMemoryRegistry) ApplyPrincipalLabels(principal AuthenticatedPrincipal) error {
	if err := validateAuthenticatedPrincipal(principal); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, entry := range r.agents {
		if entry.principal.RuntimeAgentID != principal.RuntimeAgentID {
			continue
		}
		if entry.principal.LabelRevision > principal.LabelRevision {
			continue
		}
		if entry.principal.LabelRevision == principal.LabelRevision &&
			equalAuthenticatedPrincipal(entry.principal, principal) {
			entry.principalMissing = false
			continue
		}
		entry.principal = clonePrincipal(principal)
		entry.principalMissing = false
		r.recordOperationsChangeLocked(OperationsRuntimeAgent, entry.registration.InstanceID)
	}
	return nil
}

func equalAuthenticatedPrincipal(left, right AuthenticatedPrincipal) bool {
	if left.RuntimeAgentID != right.RuntimeAgentID || left.LabelRevision != right.LabelRevision ||
		len(left.Labels) != len(right.Labels) {
		return false
	}
	for index := range left.Labels {
		if left.Labels[index] != right.Labels[index] {
			return false
		}
	}
	return true
}

// PrincipalRuntimeObservations resolves one catalog page under a single
// liveness clock. Expired unallocated instances are not durable liveness.
func (r *InMemoryRegistry) PrincipalRuntimeObservations(ids []string) map[string]*RuntimeAgentObservation {
	selected := make(map[string]*agentEntry, len(ids))
	for _, id := range ids {
		if validateAuthenticatedPrincipal(AuthenticatedPrincipal{RuntimeAgentID: id, Labels: []string{}, LabelRevision: 1}) == nil {
			selected[id] = nil
		}
	}
	if len(selected) == 0 {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	now := r.monotonicNow()
	for _, entry := range r.agents {
		id := entry.principal.RuntimeAgentID
		prior, wanted := selected[id]
		if !wanted {
			continue
		}
		r.expireEntry(entry, now)
		live := principalInstanceIsLive(entry, now)
		if len(entry.allocationIDs) == 0 && !live {
			continue
		}
		// Late observations from a retiring owner do not replace the live
		// process. Use recency only between observations of the same class.
		if prior != nil && principalInstanceIsLive(prior, now) != live {
			if live {
				selected[id] = entry
			}
			continue
		}
		if prior == nil || prior.lastSeenAt.Before(entry.lastSeenAt) ||
			(prior.lastSeenAt.Equal(entry.lastSeenAt) && prior.registration.InstanceID < entry.registration.InstanceID) {
			selected[id] = entry
		}
	}
	observations := make(map[string]*RuntimeAgentObservation, len(selected))
	for id, entry := range selected {
		if entry != nil {
			live := r.runtimeObservation(entry)
			observations[id] = &live
		}
	}
	return observations
}
