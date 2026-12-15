package transform

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/operations"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func researchChoices(s resolved.ResolvedStage) map[string]contracts.ResearchAction {
	choices := map[string]contracts.ResearchAction{}
	if g := s.ActionGate; g != nil {
		for alias, a := range g.Choices {
			choices[alias] = contracts.ResearchAction{Kind: a.Kind, Tokens: a.Tokens, Workflow: a.Workflow, Digest: a.Digest}
		}
	}
	return choices
}

func pinnedInputs(s runstore.StageExecution, c operations.Call, slots ...string) bool {
	for _, k := range slots {
		pin := s.StageContext.Artifacts[k].Artifact
		if pin == nil || !pin.SameExact(c.Inputs[k]) {
			return false
		}
	}
	return true
}

// A supplied history is not a Scheduler receipt. Only the exact state
// published on the incoming edge can carry evidence between decisions.
func (t stageTx) coverageState(ctx context.Context, c operations.Call) error {
	if c.Inputs["state"].Namespace == "inputs" {
		return nil
	}
	stage, err := t.runs.SuccessfulPredecessor(ctx, c.RunID, t.name)
	if errors.Is(err, runstore.ErrNotFound) {
		return invalid()
	}
	if err != nil {
		return err
	}
	spec, err := resolved.DecodeResolvedStageSnapshot(stage.StageSpecSnapshot)
	if err != nil || spec.Operation == nil || spec.Operation.Ref != contracts.ApplyActionResult ||
		stage.AcceptedResult == nil || !stage.AcceptedResult.Artifacts["state"].SameExact(c.Inputs["state"]) ||
		!pinnedInputs(stage, c, "source") || stage.StageContext.Artifacts["decision"].Artifact == nil {
		return invalid()
	}
	return nil
}

// Follow the committed join and at most eight private Stages. The immutable
// next edge identifies the successful attempt even when a destination retried.
func (t stageTx) researchExecution(ctx context.Context, c operations.Call) (artifactops.ResearchExecution, error) {
	var w artifactops.ResearchExecution
	cursor := t.name
	var result *contracts.ArtifactRef
	var amount int64
	for depth := 0; depth <= resolved.MaxCallStages+1; depth++ {
		stage, err := t.runs.SuccessfulPredecessor(ctx, c.RunID, cursor)
		if errors.Is(err, runstore.ErrNotFound) {
			return w, invalid()
		}
		if err != nil {
			return w, err
		}
		spec, err := resolved.DecodeResolvedStageSnapshot(stage.StageSpecSnapshot)
		if err != nil || stage.AcceptedResult == nil {
			return w, invalid()
		}
		out := stage.AcceptedResult.Artifacts
		switch {
		case c.Inputs["selection"].Revision != nil:
			if spec.Operation == nil || spec.Operation.Ref != contracts.ComparePredictions ||
				!out["comparison"].SameExact(c.Inputs["comparison"]) || !pinnedInputs(stage, c, "tree", "selection") {
				return w, invalid()
			}
			return w, nil
		case depth == 0:
			if spec.Operation == nil || spec.Operation.Ref != contracts.ArtifactCopyOperation ||
				!out["copied"].SameExact(c.Inputs["result"]) {
				return w, invalid()
			}
			result = stage.StageContext.Artifacts["source"].Artifact
			if result == nil {
				return w, invalid()
			}
		case spec.Operation != nil && spec.Operation.Ref == contracts.SelectAction:
			if depth < 2 || !out["decision"].SameExact(c.Inputs["decision"]) || !pinnedInputs(stage, c, "state", "source") ||
				stage.StageContext.TokenBudget == nil || spec.ActionGate == nil {
				return w, invalid()
			}
			w.Selection = stage.StageExecutionID
			w.Before = *stage.StageContext.TokenBudget
			w.After = *c.TokenBudget
			w.Policy, err = contracts.ParseResearchPolicy(spec.Operation.Arguments)
			if err != nil {
				return w, invalid()
			}
			w.Actions = researchChoices(spec)
			for alias, a := range spec.ActionGate.Choices {
				if a.NextStage == cursor {
					if w.Action != "" || a.Tokens != amount {
						return w, invalid()
					}
					w.Action = alias
				}
			}
			if w.Action == "" {
				return w, invalid()
			}
			return w, nil
		default:
			if depth == 1 {
				found := false
				for _, item := range out {
					found = found || item.SameExact(*result)
				}
				if !found {
					return w, invalid()
				}
				w.Execution = stage.StageExecutionID
			}
			n, err := spec.TokenAmount()
			if err != nil || n > 0 && (stage.AdmittedAt == nil || stage.Attempt != 1) || n > contracts.MaxExactInteger-amount {
				return w, invalid()
			}
			amount += n
		}
		cursor = stage.StageName
	}
	return w, invalid()
}
