package streamline

type operationPhase uint8

const (
	operationReady operationPhase = iota
	mainInFlight
	toolExpected
	compactorInFlight
	checkpointPending
	operationClosed
)

// Each accepted transition replaces the state, so the selected tool and the
// capture flag cannot survive their turn. Delivery, usage and session effects
// stay with the host. A failed operation can still replay its last reply.
type operationState struct {
	phase    operationPhase
	tool     string // only in toolExpected
	captured bool   // only during a model call
}

func (s operationState) allows(name string, allowed map[string]struct{}) bool {
	switch name {
	case "before_model", "context", "before_compactor":
		return s.phase == operationReady
	case "after_model":
		return s.phase == mainInFlight
	case "model_content", "model_failed":
		return (s.phase == mainInFlight || s.phase == compactorInFlight) && (name != "model_content" || !s.captured)
	case "after_compactor":
		return s.phase == compactorInFlight
	case "checkpoint":
		return s.phase == checkpointPending
	default:
		_, declared := allowed[name]
		return s.phase == toolExpected && s.tool == name && declared
	}
}
