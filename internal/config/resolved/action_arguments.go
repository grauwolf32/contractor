package resolved

import (
	"fmt"
	"maps"
	"reflect"
	"slices"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// A binding lives only on the pinned target. A Worker receives either the
// decision fields or the fully resolved local parameters, never this map.
type ActionBinding struct {
	Slot   ParameterSlot `json:"slot" strictjson:"required"`
	Source string        `json:"source" strictjson:"required"`
	Name   string        `json:"name,omitempty"`
	Value  string        `json:"value,omitempty"`
}

func (w ResolvedWorkflow) validateActionGate(s ResolvedStage) error {
	g := s.ActionGate
	var menu *contracts.ActionMenu
	if g != nil {
		menu = g.Menu
	}
	for _, a := range s.Agents {
		if err := menu.Validate(a.Template); err != nil {
			return err
		}
	}
	if g == nil {
		return nil
	}
	if menu == nil {
		if len(g.Sources)+len(g.VisibleParameters) != 0 {
			return fmt.Errorf("action bindings require a menu")
		}
		for _, t := range g.Choices {
			if len(t.Parameters) != 0 {
				return fmt.Errorf("action arguments require a menu")
			}
		}
		return nil
	}
	if len(s.Agents) != 1 || s.Planner.Selector() != PassthroughPlanner || s.Session != contracts.WorkerSessionIsolated ||
		len(s.Result.Artifacts) != 1 || g.Artifact != "decision" || g.Field != "action" || len(g.Choices) != len(menu.Actions) ||
		menu.AllowStop != (s.ResultGate != nil) || (s.ResultGate != nil && (s.ResultGate.Field != "kind" || s.ResultGate.Equals != "stop")) {
		return fmt.Errorf("action selector needs one isolated passthrough Worker and a decision")
	}
	for _, a := range s.Agents {
		from := s.Result.Artifacts[g.Artifact].From
		if a.Template.Summarizer != nil || from == nil || *from != (ArtifactBinding{a.Namespace, "decision"}) {
			return fmt.Errorf("invalid action result binding")
		}
	}
	forbidden := ""
	if op := w.Stages[w.EntryStage].Operation; op != nil && op.Ref == contracts.ParameterToArtifact {
		forbidden = op.Arguments[contracts.ParameterArtifactArgument].Name
	}
	for i, name := range g.VisibleParameters {
		if _, ok := w.Parameters[name]; !ok || slices.Contains(g.VisibleParameters[:i], name) || name == forbidden {
			return fmt.Errorf("invalid visible parameter %q", name)
		}
	}
	if len(g.Sources) > contracts.MaxActions || len(g.VisibleParameters) > contracts.MaxActions {
		return fmt.Errorf("action selector has too many sources")
	}
	allowed := map[ArtifactBinding]bool{}
	for alias, src := range g.Sources {
		allowed[ArtifactBinding{src.Namespace, src.Name}] = true
		slot, ok := w.Inputs[src.Name]
		if src.Namespace != "inputs" || !src.Required || !ok || !slot.Required || slot.MaterialSet || ValidateMapKey("source", alias) != nil {
			return fmt.Errorf("invalid action input %q", alias)
		}
	}
	private := map[string]bool{}
	for alias, t := range g.Choices {
		spec, ok := menu.Actions[alias]
		if !ok || spec.MaxArgumentBytes != contracts.MaxActionBytes || len(t.Parameters) > contracts.MaxActions {
			return fmt.Errorf("invalid action %q", alias)
		}
		open := 0
		for name, b := range t.Parameters {
			if ValidateMapKey("parameter", name) != nil || b.Slot.Validate() != nil {
				return fmt.Errorf("invalid action parameter")
			}
			switch b.Source {
			case "parameter":
				p, ok := w.Parameters[b.Name]
				if !ok || (b.Slot.Required && !p.Required) || b.Value != "" || b.Name == forbidden {
					return fmt.Errorf("invalid parameter source for %q", name)
				}
			case "literal":
				if !b.Slot.Accepts(b.Value) || b.Name != "" {
					return fmt.Errorf("invalid literal for %q", name)
				}
			case "decision":
				if b.Name != "" || b.Value != "" || !reflect.DeepEqual(spec.Fields[name], contracts.ActionParameter(b.Slot)) {
					return fmt.Errorf("mismatched decision field %q", name)
				}
				open++
			default:
				return fmt.Errorf("unknown argument source")
			}
		}
		if open != len(spec.Fields) {
			return fmt.Errorf("unexpected decision field")
		}
		path, _, err := w.callPath(t)
		if err != nil {
			return err
		}
		available := maps.Clone(allowed)
		for _, name := range path {
			if private[name] {
				return fmt.Errorf("overlapping action paths")
			}
			private[name] = true
			stage := w.Stages[name]
			for _, in := range stage.Context.Artifacts {
				if !available[ArtifactBinding{in.Namespace, in.Name}] {
					return fmt.Errorf("unavailable action input")
				}
			}
			if len(stage.Result.Artifacts) > contracts.MaxActions {
				return fmt.Errorf("too many action results")
			}
			for _, out := range stage.Result.Artifacts {
				if out.From == nil || available[*out.From] {
					return fmt.Errorf("invalid action result")
				}
				available[*out.From] = out.Required
			}
			if stage.Session != contracts.WorkerSessionIsolated || stage.ActionGate != nil || stage.ResultGate != nil || stage.Context.Workspace != nil || len(stage.Context.Documents) > 0 {
				return fmt.Errorf("expected isolated action stage")
			}
			if op := stage.Operation; op != nil {
				switch op.Ref {
				case contracts.ArtifactCopyOperation, contracts.DocumentValidate, contracts.ManifestCheck:
				default:
					return fmt.Errorf("unsupported action operation")
				}
				for _, arg := range op.Arguments {
					if arg.Source != "literal" {
						return fmt.Errorf("action operations require fixed arguments")
					}
				}
			} else if stage.Planner.Selector() != PassthroughPlanner || len(stage.Agents) != 1 {
				return fmt.Errorf("expected a single passthrough action agent")
			}
			for _, agent := range stage.Agents {
				if agent.Template.IsToolWorker() {
					return fmt.Errorf("action requires model Worker")
				}
				for _, sel := range agent.Template.Toolsets {
					if SelectsActiveCheckTool(sel, agent.Template.SandboxProfile) || SelectsFindingProposalTool(sel) {
						return fmt.Errorf("active tool in action")
					}
				}
				if t.Agent != "" {
					r := agent.Template.Ref
					if len(path) != 1 || t.Agent != r.TemplateID+"@"+r.Version || t.Digest != r.Digest || spec.Description != agent.Template.Description {
						return fmt.Errorf("agent action differs from pinned template")
					}
				}
			}
		}
		if t.Agent != "" && (len(t.Parameters) != 1 || t.Parameters["task"].Source != "decision" || !t.Parameters["task"].Slot.Required || len(w.Stages[t.NextStage].Agents) != 1) {
			return fmt.Errorf("invalid agent task")
		}
	}
	return nil
}

func (t ActionTarget) Bind(parent, decision map[string]string) (map[string]string, error) {
	result := map[string]string{}
	for name := range decision {
		if t.Parameters[name].Source != "decision" {
			return nil, fmt.Errorf("unknown action field")
		}
	}
	size := 0
	for name, b := range t.Parameters {
		var v string
		var ok bool
		switch b.Source {
		case "literal":
			v, ok = b.Value, true
		case "parameter":
			v, ok = parent[b.Name]
		case "decision":
			// Run admission checks fixed bindings only.
			if decision == nil {
				continue
			}
			v, ok = decision[name]
		default:
			return nil, fmt.Errorf("invalid binding")
		}
		if !ok && !b.Slot.Required {
			continue
		}
		if !ok || !b.Slot.Accepts(v) {
			return nil, fmt.Errorf("invalid action field %q", name)
		}
		size += len(name) + len(v)
		if size > contracts.MaxActionBytes {
			return nil, fmt.Errorf("action parameters exceed 8192 bytes")
		}
		result[name] = v
	}
	return result, nil
}

// ArgumentBudget leaves Runtime enough information to reject an oversized
// decision before publication, without exposing fixed fields or values.
func (t ActionTarget) ArgumentBudget(parent map[string]string) (int, error) {
	fixed, err := t.Bind(parent, nil)
	if err != nil {
		return 0, err
	}
	remaining := contracts.MaxActionBytes
	for name, value := range fixed {
		remaining -= len(name) + len(value)
	}
	minimum := 0
	for name, b := range t.Parameters {
		if b.Source != "decision" || !b.Slot.Required {
			continue
		}
		n := b.Slot.MinLength
		if len(b.Slot.Enum) > 0 {
			n = len(b.Slot.Enum[0])
			for _, v := range b.Slot.Enum[1:] {
				n = min(n, len(v))
			}
		}
		minimum += len(name) + n
	}
	if remaining < minimum {
		return 0, fmt.Errorf("no valid action fits the argument limit")
	}
	return remaining, nil
}

// ValidateParameterValues checks direct uses and all fixed projections,
// including choices that might never be selected.
func (w ResolvedWorkflow) ValidateParameterValues(parameters map[string]string) error {
	for name, value := range parameters {
		if p, ok := w.Parameters[name]; ok && !p.Accepts(value) {
			return fmt.Errorf("invalid parameter %q", name)
		}
	}
	for _, s := range w.Stages {
		if g := s.ActionGate; g != nil && g.Menu != nil {
			for _, t := range g.Choices {
				if _, err := t.ArgumentBudget(parameters); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// Selection comes from a single bounded exact read, including the stop test.
type Selection struct {
	Next       string
	Alias      string
	Parameters map[string]string
}

func (s ResolvedStage) SelectDecision(data []byte, producer string, parent map[string]string) (Selection, error) {
	g := s.ActionGate
	if g == nil || g.Menu == nil {
		next, err := s.SelectNext(data)
		return Selection{Next: next}, err
	}
	var d struct {
		Schema    string            `json:"schema"`
		Producer  string            `json:"producer"`
		Kind      string            `json:"kind"`
		Action    *string           `json:"action"`
		Arguments map[string]string `json:"arguments"`
	}
	if len(data) > MaxResultGateBytes || !utf8.Valid(data) || !strictjson.ValidUnicodeEscapes(data) || strictjson.DecodeNonNull(data, &d) != nil || d.Schema != "contractor.call-decision.v1" || d.Producer != producer || producer == "" {
		return Selection{}, fmt.Errorf("invalid action receipt")
	}
	if d.Kind == "stop" && d.Action == nil && d.Arguments == nil && g.Menu.AllowStop && s.ResultGate != nil {
		return Selection{Next: s.ResultGate.NextStage}, nil
	}
	if d.Kind != "execute" || d.Action == nil || d.Arguments == nil {
		return Selection{}, fmt.Errorf("invalid action variant")
	}
	return g.selectAction(*d.Action, parent, d.Arguments)
}

func (g ActionGate) selectAction(alias string, parent, arguments map[string]string) (Selection, error) {
	t, ok := g.Choices[alias]
	if !ok {
		return Selection{}, fmt.Errorf("unknown action")
	}
	args, err := t.Bind(parent, arguments)
	if err != nil {
		return Selection{}, err
	}
	return Selection{Next: t.NextStage, Alias: alias, Parameters: args}, nil
}

// ActionStages returns the private stages and copy join owned by a choice.
func (w ResolvedWorkflow) ActionStages(t ActionTarget) ([]string, error) {
	path, _, err := w.callPath(t)
	if err != nil {
		return nil, err
	}
	return append(path, w.Stages[path[len(path)-1]].On.Succeeded.NextStage), nil
}
