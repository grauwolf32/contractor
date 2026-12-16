package scheduler

import (
	"context"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
)

func (w executableWorkflow) resumedAuthor() bool {
	return w.stage.Operation == nil && w.stageName != w.workflow.EntryStage && w.workflow.Stages[w.workflow.EntryStage].CanAskHuman()
}

func (w executableWorkflow) activeDeadline(run runstore.WorkflowRun, stage time.Time) time.Time {
	if h := run.WorkerCheckpoint; h != nil && h.LocalResume() && run.InputActiveUntil != nil {
		return *run.InputActiveUntil
	}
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
		source = h.GenerationID()
		mode := "resume"
		if w.stage.CanAskHuman() && h.Generation == "" {
			mode = contracts.ResumeAndAsk
		}
		bindings[0].Checkpoint = &contracts.WorkerCheckpoint{Mode: mode, Artifact: h.Artifact.Clone()}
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

// Expiry never occupies an execution lane, reads a transcript or contacts a
// Runtime. Release recovery picks up the terminal allocation independently.
func (s *Scheduler) expireWorkerUpload(ctx context.Context) error {
	p, ok := s.persistence.(interface {
		expireUpload(context.Context, string, time.Duration, []string, time.Time) (string, error)
	})
	if !ok {
		return nil
	}
	claim, err := s.newID("claim_")
	if err != nil {
		return err
	}
	op, cancel := context.WithTimeout(ctx, s.options.OperationTimeout)
	defer cancel()
	s.claimMu.Lock()
	run, err := p.expireUpload(op, claim, s.options.ClaimDuration, s.activeRunIDs(), s.now())
	s.claimMu.Unlock()
	if err == nil && run != "" {
		s.capacity.forget(run)
		if s.options.GatewayRecovery != nil {
			s.options.GatewayRecovery.EndRun(run)
		}
	}
	return err
}

func (p *PostgresPersistence) expireUpload(ctx context.Context, claim string, duration time.Duration, excluded []string, now time.Time) (string, error) {
	var run string
	err := pg.InTx(ctx, p.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		store := runstore.NewPostgresTxStore(tx, p.storage)
		var err error
		run, err = store.ClaimExpiredWorkerUpload(ctx, claim, duration, excluded)
		if err != nil || run == "" {
			return err
		}
		f := stageDeadlineFailure()
		term := runstore.StageTermination{Outcome: runstore.TerminationInterrupted, Code: f.Code, Message: f.Message, OccurredAt: now}
		return p.finishUnrecoverable(ctx, tx, store, run, runstore.RunRunning, runstore.RunFailed, runstore.Reason{Code: f.Code}, term, "abort_"+claim)
	})
	return run, err
}
