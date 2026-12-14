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

// Matches rejects ambiguous JSON, missing fields and non-string values. It
// never interprets expressions, nested paths or a latest artifact binding.
func (g ResultGate) Matches(data []byte) (bool, error) {
	if len(data) > MaxResultGateBytes || !utf8.Valid(data) {
		return false, fmt.Errorf("resultGate JSON exceeds its byte or UTF-8 contract")
	}
	var object map[string]json.RawMessage
	if err := strictjson.DecodeNonNull(data, &object); err != nil {
		return false, err
	}
	var value string
	if err := strictjson.DecodeNonNull(object[g.Field], &value); err != nil {
		return false, fmt.Errorf("resultGate field must be a string: %w", err)
	}
	return value == g.Equals, nil
}
