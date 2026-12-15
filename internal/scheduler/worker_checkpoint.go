package scheduler

import (
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func (w executableWorkflow) resumedAuthor() bool {
	return w.stage.Operation == nil && w.stageName != w.workflow.EntryStage && w.workflow.Stages[w.workflow.EntryStage].CanAskHuman()
}

func (w executableWorkflow) activeDeadline(run runstore.WorkflowRun, stage time.Time) time.Time {
	if w.resumedAuthor() && run.InputActiveUntil != nil && run.InputActiveUntil.Before(stage) {
		return *run.InputActiveUntil
	}
	return stage
}

func workerBindingRequirements(run runstore.WorkflowRun, w executableWorkflow, e runstore.StageExecution) ([]controlplane.BindingRequirement, error) {
	bindings, err := auditBindingRequirements(run, w, e.StageContext)
	if err != nil || !w.resumedAuthor() && !w.stage.CanAskHuman() {
		return bindings, err
	}
	source := e.StageExecutionID
	if len(bindings) != 1 {
		return nil, errInvalidRunState
	}
	if w.resumedAuthor() {
		h := run.WorkerCheckpoint
		if h == nil || h.Phase != "resume" || h.Holder != e.StageExecutionID || run.InputActiveUntil == nil {
			return nil, errInvalidRunState
		}
		source = h.Source
		bindings[0].Checkpoint = &contracts.WorkerCheckpoint{Mode: "resume", Artifact: h.Artifact.Clone()}
	}
	selected, err := w.workflow.Stages[w.workflow.EntryStage].SelectQuestion()
	if err != nil {
		return nil, err
	}
	op := w.workflow.Stages[selected.Next].Operation
	if op == nil {
		return nil, errInvalidRunState
	}
	form, err := resolved.InputForm(op.Arguments)
	if err != nil {
		return nil, err
	}
	bindings[0].AskHuman = &contracts.HumanQuestionPolicy{SourceStageExecutionID: source, Options: form.Options}
	return bindings, nil
}
