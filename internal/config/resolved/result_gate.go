package resolved

import (
	"encoding/json"
	"fmt"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	MaxRepeatIterations      = 16
	MaxRepeatStages          = 8
	MaxResultGateBytes       = 32 << 10
	MaxResultGateEqualsBytes = 128
)

// ResultGate is the exact-result branch compiled from a bounded repeat. The
// default remains on.succeeded; matching the top-level string selects NextStage.
type ResultGate struct {
	Artifact  string `json:"artifact" strictjson:"required"`
	Field     string `json:"field" strictjson:"required"`
	Equals    string `json:"equals" strictjson:"required"`
	NextStage string `json:"nextStage" strictjson:"required"`
}

func validateResultGate(stage ResolvedStage) error {
	gate := stage.ResultGate
	if gate == nil {
		return nil
	}
	if err := ValidateWorkflowName("resultGate field", gate.Field); err != nil {
		return err
	}
	if len(gate.Field) > 64 || len(gate.Equals) == 0 || len(gate.Equals) > MaxResultGateEqualsBytes || !utf8.ValidString(gate.Equals) {
		return fmt.Errorf("resultGate requires a field of at most 64 bytes and a nonempty UTF-8 comparison of at most 128 bytes")
	}
	if err := ValidateWorkflowName("resultGate target", gate.NextStage); err != nil {
		return err
	}
	slot, ok := stage.Result.Artifacts[gate.Artifact]
	if !ok || !slot.Required || len(slot.MediaTypes) != 1 || slot.MediaTypes[0] != "application/json" {
		return fmt.Errorf("resultGate must name a required application/json result")
	}
	if stage.On.Succeeded.Kind != TransitionNext || stage.On.Succeeded.NextStage == gate.NextStage {
		return fmt.Errorf("resultGate requires a distinct ordinary next transition")
	}
	return nil
}

// SelectNext resolves an exact successful result into the next pinned Stage.
// Repeat has an explicit continuation for every non-matching string.
func (g ResultGate) SelectNext(data []byte, continuation string) (string, error) {
	return selectResultTarget(data, g.Field, map[string]string{g.Equals: g.NextStage}, continuation)
}

// A closed action table has no continuation: an unknown choice is an error.
// The payload can supply a key, never a Stage name, reference or path.
func selectResultTarget(data []byte, field string, targets map[string]string, continuation string) (string, error) {
	if len(data) > MaxResultGateBytes || !utf8.Valid(data) {
		return "", fmt.Errorf("resultGate JSON exceeds its byte or UTF-8 contract")
	}
	var object map[string]json.RawMessage
	if err := strictjson.DecodeNonNull(data, &object); err != nil {
		return "", err
	}
	var value string
	if err := strictjson.DecodeNonNull(object[field], &value); err != nil {
		return "", fmt.Errorf("resultGate field must be a string: %w", err)
	}
	if next, found := targets[value]; found {
		if value == "" || next == "" {
			return "", fmt.Errorf("empty resultGate choice or target")
		}
		return next, nil
	}
	if continuation == "" {
		return "", fmt.Errorf("resultGate choice is not declared")
	}
	return continuation, nil
}
