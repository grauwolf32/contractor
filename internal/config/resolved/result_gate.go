package resolved

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	MaxActionChoices         = contracts.MaxActions
	MaxCallStages            = 8
	CallJoinStage            = "join"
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
	AskHuman          bool                       `json:"askHuman,omitempty"`
	Menu              *contracts.ActionMenu      `json:"menu,omitempty"`
	VisibleParameters []string                   `json:"visibleParameters,omitempty"`
	Sources           map[string]ContextArtifact `json:"sources,omitempty"`
	Artifact          string                     `json:"artifact,omitempty"`
	Field             string                     `json:"field,omitempty"`
	Choices           map[string]ActionTarget    `json:"choices" strictjson:"required"`
}

type ActionTarget struct {
	Kind       string                   `json:"kind,omitempty"`
	Tokens     int64                    `json:"tokens,omitempty"`
	Workflow   string                   `json:"workflow,omitempty"`
	Agent      string                   `json:"agent,omitempty"`
	Parameters map[string]ActionBinding `json:"parameters,omitempty"`
	Digest     string                   `json:"digest" strictjson:"required"`
	NextStage  string                   `json:"nextStage" strictjson:"required"`
}

// callPath follows the compiler's ordinary success edges up to the reserved
// copy that exports a private result. A callee may itself contain copies.
func (w ResolvedWorkflow) callPath(target ActionTarget) ([]string, ResolvedStage, error) {
	path := make([]string, 0, MaxCallStages)
	cursor := target.NextStage
	for {
		stage, ok := w.Stages[cursor]
		if !ok || stage.On.Succeeded.Kind != TransitionNext {
			break
		}
		if len(path) > 0 && stage.Operation != nil && stage.Operation.Ref == contracts.ArtifactCopyOperation {
			prefix, reserved := strings.CutSuffix(cursor, CallJoinStage)
			in := stage.Context.Artifacts["source"]
			out := stage.Result.Artifacts["copied"].From
			if reserved && strings.HasSuffix(prefix, "_") && strings.HasPrefix(target.NextStage, prefix) && strings.HasPrefix(in.Namespace, prefix) &&
				out != nil && !strings.HasPrefix(out.Namespace, prefix) {
				return path, stage, nil
			}
		}
		if len(path) == MaxCallStages {
			break
		}
		path = append(path, cursor)
		cursor = stage.On.Succeeded.NextStage
	}
	return nil, ResolvedStage{}, fmt.Errorf("missing call join for %q", target.NextStage)
}

func validateResultGate(stage ResolvedStage) error {
	if stage.CheckBeforeNext && !stage.ChecksWorkerResults() {
		return fmt.Errorf("checkBeforeNext requires an isolated single-output Worker handoff")
	}
	if stage.CanAskHuman() {
		return validateAuthor(stage)
	}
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
			ref := target.Workflow
			if target.Agent != "" {
				if ref != "" || a.Menu == nil {
					return fmt.Errorf("invalid agent target")
				}
				ref = target.Agent
			}
			_, err := ParseSelector(ref)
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
	if stage.ActionGate != nil && stage.ActionGate.Menu != nil {
		return "", fmt.Errorf("typed action requires a producer and argument validation")
	}
	if len(data) > MaxResultGateBytes || !utf8.Valid(data) || !strictjson.ValidUnicodeEscapes(data) {
		return "", fmt.Errorf("resultGate JSON exceeds its byte limit or contains invalid Unicode")
	}
	var object map[string]json.RawMessage
	if err := strictjson.DecodeNonNull(data, &object); err != nil {
		return "", err
	}
	field := func(name string) (string, error) {
		var value string
		if err := strictjson.DecodeNonNull(object[name], &value); err != nil {
			return "", fmt.Errorf("resultGate field must be a string: %w", err)
		}
		return value, nil
	}
	if g := stage.ResultGate; g != nil {
		stop, err := field(g.Field)
		if err != nil {
			return "", err
		}
		if stop == g.Equals {
			if stop == "" || g.NextStage == "" {
				return "", fmt.Errorf("empty resultGate choice or target")
			}
			return g.NextStage, nil
		}
		if stage.ActionGate == nil {
			if stage.On.Succeeded.NextStage == "" {
				return "", fmt.Errorf("missing resultGate continuation")
			}
			return stage.On.Succeeded.NextStage, nil
		}
	}
	a := stage.ActionGate
	if a == nil {
		return "", fmt.Errorf("no result selector")
	}
	// The payload supplies only a key into the pinned choice table.
	alias, err := field(a.Field)
	if err != nil {
		return "", err
	}
	target, ok := a.Choices[alias]
	if !ok || alias == "" || target.NextStage == "" {
		return "", fmt.Errorf("resultGate choice is not declared")
	}
	return target.NextStage, nil
}
