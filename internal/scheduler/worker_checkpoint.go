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

// Successor creation can commit before the release RPC completes. Both a
// fresh owner wait and the first fork reader require the exact source's
// terminal marker. The release monitor owns retries after an incomplete RPC.
func (s *Scheduler) requireCheckpointRelease(ctx context.Context, h *runstore.WorkerCheckpointHold) error {
	if h == nil {
		return errInvalidRunState
	}
	rows, err := s.store.ListStageAllocations(ctx, h.Source)
	if err != nil {
		return err
	}
	if len(rows) != 1 || rows[0].AllocationID != h.Allocation {
		return errInvalidRunState
	}
	if rows[0].ReleaseCompletedAt == nil {
		return ErrDeferred
	}
	return nil
}

func (w executableWorkflow) activeDeadline(run runstore.WorkflowRun, stage time.Time) time.Time {
	if w.stage.Fork != nil && run.StartedAt != nil {
		if until := run.StartedAt.Add(w.stage.StageTimeoutSeconds.Duration(0)); until.Before(stage) {
			stage = until
		}
	}
	if h := run.WorkerCheckpoint; h != nil && h.Fork != nil && w.stage.Fork != nil && !w.stage.Fork.Capture() {
		if until := time.UnixMicro(h.DeadlineUS); until.Before(stage) {
			return until
		}
	}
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
	if step := w.stage.Fork; err == nil && step != nil {
		if len(bindings) != 1 {
			return nil, errInvalidRunState
		}
		if step.Capture() {
			bindings[0].Checkpoint = &contracts.WorkerCheckpoint{Mode: contracts.CaptureContext, Artifact: contracts.CheckpointBinding(run.RunID, e.StageExecutionID)}
		} else if !step.Join() || step.Resume {
			h := run.WorkerCheckpoint
			if h == nil || h.Fork == nil || *h.Fork != *step || h.Holder != e.StageExecutionID || h.Phase != "accepted" {
				return nil, errInvalidRunState
			}
			mode := contracts.ForkContext
			if step.Join() {
				mode = contracts.JoinContext
			}
			bindings[0].Checkpoint = &contracts.WorkerCheckpoint{Mode: mode, Artifact: h.Artifact.Clone()}
		}
		return bindings, nil
	}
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
		var state runstore.WorkflowRunState
		run, state, err = store.ClaimExpiredWorkerUpload(ctx, claim, duration, excluded)
		if err != nil || run == "" {
			return err
		}
		f := stageDeadlineFailure()
		term := runstore.StageTermination{Outcome: runstore.TerminationInterrupted, Code: f.Code, Message: f.Message, OccurredAt: now}
		return p.finishUnrecoverable(ctx, tx, store, run, state, runstore.RunFailed, runstore.Reason{Code: f.Code}, term, "abort_"+claim)
	})
	return run, err
}

// The last result is still a fenced candidate. Its acceptance, the pins and
// the last reader's release are committed by the same progression transaction.
func forkInputs(run runstore.WorkflowRun, w executableWorkflow, prior *runstore.StageExecution) (map[string]runstore.PinnedContextArtifact, error) {
	h := run.WorkerCheckpoint
	count := w.stage.Fork.Count
	if h == nil || h.Fork == nil || h.Fork.Position != count || len(h.ForkRevisions) != count-1 || prior == nil || h.Holder != prior.StageExecutionID ||
		prior.CandidateResult == nil || len(prior.CandidateResult.Artifacts) != 1 {
		return nil, errInvalidRunState
	}
	inputs := make(map[string]runstore.PinnedContextArtifact, count)
	for i := 1; i <= count; i++ {
		key := resolved.ForkInput(i)
		decl := w.stage.Context.Artifacts[key]
		ref := contracts.ArtifactRef{Namespace: decl.Namespace, Name: decl.Name}
		if i < count {
			ref.Revision = new(h.ForkRevisions[i-1])
		} else {
			for _, value := range prior.CandidateResult.Artifacts {
				if value.Namespace != decl.Namespace || value.Name != decl.Name {
					return nil, errInvalidRunState
				}
				ref = value.Clone()
			}
		}
		if ref.ValidateExact() != nil {
			return nil, errInvalidRunState
		}
		inputs[key] = runstore.PinnedContextArtifact{Required: true, Artifact: &ref}
	}
	return inputs, nil
}
