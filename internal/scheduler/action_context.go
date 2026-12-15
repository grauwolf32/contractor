package scheduler

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func actionPin(a *runstore.ActionContext, src resolved.ContextArtifact) (contracts.ArtifactRef, bool) {
	for _, r := range a.Pins {
		if r.Namespace == src.Namespace && r.Name == src.Name {
			return r.Clone(), true
		}
	}
	return contracts.ArtifactRef{}, false
}

// Resolve the private inputs before the deciding Worker is admitted. They
// are retained as pins only, never as router-visible context aliases.
func (s *Scheduler) pinActionContext(ctx context.Context, run runstore.WorkflowRun, w executableWorkflow, c stageExecutionConfiguration, out *runstore.StageContextSnapshot) error {
	if g := w.stage.ActionGate; g != nil && g.Menu != nil {
		a := &runstore.ActionContext{ProducerStage: w.stageName}
		out.Action = a
		var refs []contracts.ArtifactRef
		for _, key := range slices.Sorted(maps.Keys(g.Sources)) {
			src := g.Sources[key]
			refs = append(refs, contracts.ArtifactRef{Namespace: src.Namespace, Name: src.Name})
		}
		if len(refs) == 0 {
			return nil
		}
		values, err := s.artifacts.ResolveBatch(ctx, run.RunID, refs)
		if err != nil {
			return err
		}
		for i, v := range values {
			if v == nil || v.Ref.ValidateExact() != nil || v.Ref.Namespace != refs[i].Namespace || v.Ref.Name != refs[i].Name {
				return fmt.Errorf("%w: missing action input", errInvalidRunState)
			}
			if _, ok := actionPin(a, resolved.ContextArtifact{Namespace: v.Ref.Namespace, Name: v.Ref.Name}); !ok {
				a.Pins = append(a.Pins, v.Ref.Clone())
			}
		}
		return nil
	}
	prev := c.previous
	if prev == nil || prev.StageContext.Action == nil {
		return nil
	}
	a := prev.StageContext.Clone().Action
	if c.selection.Alias != "" {
		a.Alias = c.selection.Alias
		a.ProducerID = prev.StageExecutionID
		a.Pins = selectedActionInputs(w.workflow, a)
		out.Parameters = maps.Clone(c.selection.Parameters)
	} else if a.Alias == "" {
		return nil // stop
	} else {
		target := w.workflow.Stages[a.ProducerStage].ActionGate.Choices[a.Alias]
		path, err := w.workflow.ActionStages(target)
		if err != nil {
			return fmt.Errorf("%w: invalid action path", errInvalidRunState)
		}
		if prev.StageName == path[len(path)-1] {
			return nil // Leave the private join.
		}
		out.Parameters = maps.Clone(prev.StageContext.Parameters)
	}
	if prev.CandidateResult == nil {
		return fmt.Errorf("%w: action lacks a candidate", errInvalidRunState)
	}
	for _, key := range slices.Sorted(maps.Keys(prev.CandidateResult.Artifacts)) {
		ref := prev.CandidateResult.Artifacts[key]
		a.Pins = append(a.Pins, ref.Clone())
	}
	out.Action = a
	return nil
}

func (w executableWorkflow) validActionContext(run runstore.WorkflowRun, s runstore.StageContextSnapshot) bool {
	a := s.Action
	if a == nil {
		if g := w.stage.ActionGate; g != nil && g.Menu != nil {
			return false
		}
		for _, producer := range w.workflow.Stages {
			if g := producer.ActionGate; g != nil && g.Menu != nil {
				for _, t := range g.Choices {
					path, err := w.workflow.ActionStages(t)
					if err != nil || slices.Contains(path, w.stageName) {
						return false
					}
				}
			}
		}
		return reflect.DeepEqual(s.Parameters, w.stageParameters(run.Parameters))
	}
	g := w.workflow.Stages[a.ProducerStage].ActionGate
	if g == nil || g.Menu == nil {
		return false
	}
	if a.Alias == "" {
		for _, src := range g.Sources {
			if _, ok := actionPin(a, src); !ok {
				return false
			}
		}
	}
	for name, src := range w.stage.Context.Artifacts {
		pin, ok := actionPin(a, src)
		if !ok && a.Alias == "" {
			continue
		}
		v := s.Artifacts[name].Artifact
		if !ok || v == nil || !pin.SameExact(*v) {
			return false
		}
	}
	if a.Alias == "" {
		return a.ProducerStage == w.stageName && reflect.DeepEqual(s.Parameters, w.stageParameters(run.Parameters))
	}
	target, ok := g.Choices[a.Alias]
	if !ok {
		return false
	}
	path, err := w.workflow.ActionStages(target)
	if err != nil || !slices.Contains(path, w.stageName) {
		return false
	}
	decision := w.workflow.Stages[a.ProducerStage].Result.Artifacts[g.Artifact].From
	if _, ok := actionPin(a, resolved.ContextArtifact{Name: decision.Name, Namespace: decision.Namespace}); !ok {
		return false
	}
	args := map[string]string{}
	for name, v := range s.Parameters {
		if target.Parameters[name].Source == "decision" {
			args[name] = v
		}
	}
	expected, err := target.Bind(run.Parameters, args)
	return err == nil && reflect.DeepEqual(s.Parameters, expected)
}

func selectedActionInputs(w resolved.ResolvedWorkflow, a *runstore.ActionContext) []contracts.ArtifactRef {
	t := w.Stages[a.ProducerStage].ActionGate.Choices[a.Alias]
	path, _ := w.ActionStages(t) // The immutable Workflow has passed graph validation.
	needed := map[[2]string]bool{}
	for _, name := range path {
		for _, src := range w.Stages[name].Context.Artifacts {
			needed[[2]string{src.Namespace, src.Name}] = true
		}
	}
	var refs []contracts.ArtifactRef
	for _, ref := range a.Pins {
		if needed[[2]string{ref.Namespace, ref.Name}] {
			refs = append(refs, ref.Clone())
		}
	}
	return refs
}

// The incoming next edge identifies the successful attempt even when the
// current stage retried. Walk only this choice (at most eight stages plus
// the producer), never a Run history or the current head of a binding.
func (s *Scheduler) verifyActionSource(ctx context.Context, run runstore.WorkflowRun, w executableWorkflow, ex runstore.StageExecution) error {
	a := ex.StageContext.Action
	if a == nil || a.Alias == "" || ex.State != runstore.StagePreparing && ex.State != runstore.StageRunning {
		return nil
	}
	producer := w.workflow.Stages[a.ProducerStage]
	path, err := w.workflow.ActionStages(producer.ActionGate.Choices[a.Alias])
	index := slices.Index(path, ex.StageName)
	invalid := fmt.Errorf("%w: action context differs from committed selection", errInvalidRunState)
	if err != nil || index < 0 {
		return invalid
	}
	read, cancel := context.WithTimeout(ctx, s.options.OperationTimeout)
	defer cancel()
	var receipts [][]contracts.ArtifactRef
	for ; index >= 0; index-- {
		prev, err := s.store.SuccessfulPredecessor(read, run.RunID, path[index])
		if errors.Is(err, runstore.ErrNotFound) {
			return invalid
		}
		if err != nil {
			return err
		}
		if prev.RunID != run.RunID || prev.AcceptedResult == nil || prev.StageContext.Action == nil {
			return invalid
		}
		refs := prev.AcceptedResult.Artifacts
		var pins []contracts.ArtifactRef
		for _, key := range slices.Sorted(maps.Keys(refs)) {
			pins = append(pins, refs[key])
		}
		receipts = append(receipts, pins)
		if index > 0 {
			if prev.StageName != path[index-1] || prev.StageContext.Action.ProducerID != a.ProducerID {
				return invalid
			}
			continue
		}
		if prev.StageName != a.ProducerStage || prev.StageExecutionID != a.ProducerID {
			return invalid
		}
		selection, err := s.resultGateTarget(read, run, prev.StageExecutionID, producer, *prev.AcceptedResult)
		var transient *candidateVerificationError
		if errors.As(err, &transient) {
			return err
		}
		if err != nil || selection.Alias != a.Alias || !reflect.DeepEqual(selection.Parameters, ex.StageContext.Parameters) {
			return invalid
		}
		expected := *prev.StageContext.Action
		expected.Alias = a.Alias
		expected.ProducerID = a.ProducerID
		if expected.ProducerStage != a.ProducerStage {
			return invalid
		}
		expected.Pins = selectedActionInputs(w.workflow, &expected)
		for _, refs := range slices.Backward(receipts) {
			expected.Pins = append(expected.Pins, refs...)
		}
		if !reflect.DeepEqual(&expected, a) {
			return invalid
		}
	}
	return nil
}
