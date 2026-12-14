package resolved

import (
	"encoding/json"
	"fmt"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	MaxActionChoices         = 8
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

// ActionGate is compiled into the producing Stage. Each choice points to
// a disjoint pinned subgraph in this Run. No runtime catalog lookup is allowed.
type ActionGate struct {
	Artifact string                  `json:"artifact" strictjson:"required"`
	Field    string                  `json:"field" strictjson:"required"`
	Choices  map[string]ActionTarget `json:"choices" strictjson:"required"`
}

type ActionTarget struct {
	Kind      string `json:"kind,omitempty"`
	Tokens    int64  `json:"tokens,omitempty"`
	Workflow  string `json:"workflow" strictjson:"required"`
	Digest    string `json:"digest" strictjson:"required"`
	NextStage string `json:"nextStage" strictjson:"required"`
}

func validateResultGate(stage ResolvedStage) error {
	if a := stage.ActionGate; a != nil {
		slot, ok := stage.Result.Artifacts[a.Artifact]
		if !ok || !slot.Required || len(slot.MediaTypes) != 1 || slot.MediaTypes[0] != "application/json" || len(a.Field) > 64 || ValidateWorkflowName("actionGate field", a.Field) != nil {
			return fmt.Errorf("actionGate requires one top-level field and a required JSON result")
		}
		if stage.On.Succeeded.Kind != TransitionFail || stage.On.Summarized != nil || len(a.Choices) < 1 || len(a.Choices) > MaxActionChoices {
			return fmt.Errorf("actionGate requires a closed choice table and no fallback")
		}
		if g := stage.ResultGate; g != nil && (a.Artifact != g.Artifact || a.Field == g.Field) {
			return fmt.Errorf("actionGate and repeat must use different fields of the same result")
		}
		seen := map[string]bool{}
		for alias, target := range a.Choices {
			_, err := ParseSelector(target.Workflow)
			if err != nil || !contentdigest.Valid(target.Digest) || ValidateWorkflowName("alias", alias) != nil || ValidateWorkflowName("action target", target.NextStage) != nil || seen[target.NextStage] || (stage.ResultGate != nil && stage.ResultGate.NextStage == target.NextStage) {
				return fmt.Errorf("invalid actionGate choice %q", alias)
			}
			seen[target.NextStage] = true
		}
	}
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
	if stage.ActionGate == nil && (stage.On.Succeeded.Kind != TransitionNext || stage.On.Succeeded.NextStage == gate.NextStage) {
		return fmt.Errorf("resultGate requires a distinct ordinary next transition")
	}
	return nil
}

// SelectNext checks stop first. Only the continuation path needs an action.
// Both fields come from a single bounded read of the same exact revision.
func (stage ResolvedStage) SelectNext(data []byte) (string, error) {
	if g := stage.ResultGate; g != nil {
		if stage.ActionGate == nil {
			return selectResultTarget(data, g.Field, map[string]string{g.Equals: g.NextStage}, stage.On.Succeeded.NextStage)
		}
		stop, err := resultString(data, g.Field)
		if err != nil {
			return "", err
		}
		if stop == g.Equals {
			return g.NextStage, nil
		}
	}
	a := stage.ActionGate
	if a == nil {
		return "", fmt.Errorf("no result selector")
	}
	targets := make(map[string]string, len(a.Choices))
	for alias, target := range a.Choices {
		targets[alias] = target.NextStage
	}
	return selectResultTarget(data, a.Field, targets, "")
}

// A closed action table has no continuation: an unknown choice is an error.
// The payload can supply a key, never a Stage name, reference or path.
func selectResultTarget(data []byte, field string, targets map[string]string, continuation string) (string, error) {
	value, err := resultString(data, field)
	if err != nil {
		return "", err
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

func resultString(data []byte, field string) (string, error) {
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
	return value, nil
}
