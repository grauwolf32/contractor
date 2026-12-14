package gatewayrecovery

import (
	"context"
	"math"
	"time"
)

// Request contains only safe control metadata. Provider messages and secrets
// must be classified and discarded before reaching the recovery authority.
type Request struct {
	Model             string  `json:"model"`
	RequestID         string  `json:"requestId"`
	Action            string  `json:"action"`
	Code              string  `json:"code,omitempty"`
	RetryAfterSeconds float64 `json:"retryAfterSeconds,omitempty"`
}

func (r Request) Validate() error {
	// Same opaque-identifier bound used by public resource identifiers.
	const maximumIdentifierLength = 256
	if r.RequestID == "" || len(r.RequestID) > maximumIdentifierLength || r.Model == "" || len(r.Model) > maximumIdentifierLength {
		return ErrInvalid
	}
	if math.IsNaN(r.RetryAfterSeconds) || math.IsInf(r.RetryAfterSeconds, 0) || r.RetryAfterSeconds < 0 {
		return ErrInvalid
	}
	switch r.Action {
	case "acquire", "succeeded", "finished", "released":
		return nil
	case "failed":
		if ValidFailure(r.Code) {
			return nil
		}
	}
	return ErrInvalid
}

// Terminal reports the terminal update of a granted attempt: an observed
// response (succeeded, finished) or an abandoned call (released). Each one
// relinquishes the sender's probe and wait, so it stays deliverable after the
// sender's Stage began to end (SCH-R108): from a write-fenced allocation and
// while the Run is cancelling. acquire and failed are not terminal: an ending
// Stage must neither start a model call nor make its Run wait.
func (r Request) Terminal() bool {
	switch r.Action {
	case "succeeded", "finished", "released":
		return true
	default:
		return false
	}
}

// Update resolves an authenticated allocation from the Scheduler's memory binding.
func (s *Service) Update(ctx context.Context, allocationID string, request Request) (Decision, error) {
	if err := request.Validate(); err != nil {
		return Decision{}, err
	}
	if err := checkContext(ctx); err != nil {
		return Decision{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	binding := bindingKey{"allocation:" + allocationID, request.Model}
	run := s.bindings[binding]
	if run == nil {
		if request.Terminal() {
			return Decision{}, nil
		}
		return Decision{}, ErrUnavailable
	}
	route := run.bindings[binding]
	return s.update(run, binding, route.key, request, route.timeout)
}

// update holds only the process mutex; no database or network work runs here.
func (s *Service) update(run *runState, participant bindingKey, key string, request Request, timeout time.Duration) (Decision, error) {
	result := Decision{RetryAfterSeconds: s.policy.MaxDelay.Seconds()}
	state := s.routes[key]
	if state == nil {
		return result, ErrUnavailable
	}
	if _, ok := run.routes[key]; !ok {
		return result, ErrUnavailable
	}
	if !run.active && !request.Terminal() {
		return result, ErrUnavailable
	}
	now := s.now()
	switch request.Action {
	case "failed":
		// Request IDs are opaque: frame the route and ID rather than concatenate.
		receipt := key + ":" + request.RequestID
		if _, seen := run.failures[receipt]; seen {
			// A replay must not re-enrol a recovered participant in a later outage.
			return result, nil
		}
		if s.failureReceipts >= maximumFailures {
			return result, errCapacity
		}
		run.failures[receipt] = struct{}{}
		s.failureReceipts++
		if !state.blocked {
			state.blockedAt = now
			state.fastUntil = now.Add(s.policy.AutomaticWindow)
		}
		// A scheduled retry can cross the boundary. Only its failure changes
		// pace. Idle routes do not need a timer or a background model call.
		delay := periodicDelay
		if !state.periodic(now) {
			delay = s.policy.failureDelay(state.failures)
		}
		hint := time.Duration(min(request.RetryAfterSeconds, s.policy.AutomaticWindow.Seconds()) * float64(time.Second))
		delay = max(delay, hint)
		reasonChanged := state.code != request.Code
		state.blocked, state.code = true, request.Code
		if reasonChanged {
			state.notifyWaitingRuns(run.id)
		}
		state.failures++
		if next := now.Add(delay); next.After(state.next) {
			state.next = next
		}
		if state.probeID == request.RequestID && state.probeRunID == run.id {
			state.release()
		}
		s.setWaiting(run, participant, key, request.RequestID)
		run.notify()
	case "acquire":
		result.Code = state.code
		if !state.blocked {
			if s.clearWaiting(run, participant) {
				run.notify()
			}
			result.Allowed = true
			return result, nil
		}
		s.setWaiting(run, participant, key, request.RequestID)
		// Another participant may have changed the shared route's cause.
		// Wake this Run's projection even when its membership already exists.
		run.notify()
		ownProbe := state.activeProbe(now) && state.probeRunID == run.id && (state.probeID == "" || state.probeID == request.RequestID)
		if !ownProbe && (state.activeProbe(now) || now.Before(state.next)) {
			until := state.next
			if state.activeProbe(now) {
				until = state.probeUntil
			}
			result.RetryAfterSeconds = max(s.policy.InitialDelay.Seconds(), min(s.policy.MaxDelay.Seconds(), until.Sub(now).Seconds()))
			return result, nil
		}
		state.probeID, state.probeRunID, state.probeUntil = request.RequestID, run.id, now.Add(timeout+s.policy.InitialDelay)
		result.Allowed = true
	case "succeeded", "finished", "released":
		// Probe ownership controls route health. Wait ownership survives a failed
		// probe report until its acknowledgement or transfer to a retry.
		owned := state.probeID == request.RequestID && state.probeRunID == run.id
		opened := request.Action != "released" && owned && state.activeProbe(now)
		if owned {
			state.release()
		}
		if opened {
			state.blocked, state.code, state.failures = false, "", 0
			state.blockedAt, state.next, state.fastUntil = time.Time{}, time.Time{}, time.Time{}
			state.notifyWaitingRuns(run.id)
		}
		finished := run.waits[participant].requestID == request.RequestID
		if finished {
			s.clearWaiting(run, participant)
		}
		if finished || opened {
			run.notify()
		}
	}
	return result, nil
}

func (p Policy) failureDelay(failures int64) time.Duration {
	delay := p.InitialDelay
	for failures > 0 && delay < p.MaxDelay {
		if delay > p.MaxDelay/2 {
			return p.MaxDelay
		}
		delay *= 2
		failures--
	}
	return min(delay, p.MaxDelay)
}

func (s *Service) setWaiting(run *runState, participant bindingKey, key, requestID string) {
	if run.waits[participant].route != key {
		s.clearWaiting(run, participant)
		s.routes[key].waiters++
	}
	run.waits[participant] = attemptWait{route: key, requestID: requestID}
}

func (s *Service) clearWaiting(run *runState, participant bindingKey) bool {
	if old, exists := run.waits[participant]; exists {
		s.routes[old.route].waiters--
		delete(run.waits, participant)
		return true
	}
	return false
}

// Other Runs may have projected this route's old reason and be waiting for
// notification even before their next acquire.
func (r *routeState) notifyWaitingRuns(exceptRunID string) {
	if r.waiters == 0 {
		return
	}
	for id, run := range r.members {
		if id != exceptRunID && len(run.waits) != 0 {
			run.notify()
		}
	}
}
