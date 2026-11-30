package evalstore

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runcost"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// The live R21 cycle was Project SHARE -> Eval queue -> Project cost UPDATE.
// Keep the real member binding and triggers: the ordinary session-only fixture
// cannot expose a queue lock taken by Planner's Stage transition.
func TestSharedPostgresPlannerCostPrecedesEvalProjectionLock(t *testing.T) {
	f := newRecoveryFixture(t)
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	const runID = "planner-lock-run"
	f.run(t, runID, "running")
	mustTx(t, f.pool, func(s *Store) error { return f.recover(s).BindExecution(ctx, runID) })
	runs := runstore.NewPostgresStore(f.pool, artifactpgtest.NewStorage())
	if _, err := runs.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{
		StageExecutionID: "planner-lock-stage", RunID: runID, StageName: "analyze", Attempt: 1,
		LaneClass: resolved.LaneClassModel, StageSpecSchemaVersion: contracts.APIVersion,
		StageSpecSnapshot:         json.RawMessage(`{"objective":"test"}`),
		StageContextSchemaVersion: contracts.APIVersion, StageContext: runstore.StageContextSnapshot{},
	}); err != nil {
		t.Fatal(err)
	}
	start := runstore.StartPlannerParams{
		StageExecutionID: "planner-lock-stage", SessionID: "planner-lock-session", InvocationID: "planner-lock-invocation",
		StateSchemaVersion: contracts.APIVersion, InitialState: json.RawMessage(`{"step":0}`),
		Reason: runstore.Reason{Code: "planner_started"},
		RunEvent: runstore.RunEventAppend{EventID: "planner-lock-event", EventSchemaVersion: contracts.APIVersion,
			Kind: runstore.RunEventPlannerStarted, Data: json.RawMessage(`{"stageExecutionId":"planner-lock-stage","sessionId":"planner-lock-session","invocationId":"planner-lock-invocation"}`)},
	}
	holder, err := f.pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer holder.Rollback(context.Background())
	if _, err := NewTxStore(holder, artifactpgtest.NewStorage()).project(ctx, f.scope, true); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	joined := make(chan struct{})
	go func() {
		defer close(joined)
		done <- runcost.NewParticipants(f.pool, artifactpgtest.NewStorage()).StartPlanner(ctx, start)
	}()
	t.Cleanup(func() { cancel(); <-joined })
	for {
		var waiting bool
		if err := f.pool.QueryRow(ctx, `SELECT EXISTS (
SELECT 1 FROM pg_stat_activity WHERE $1::integer = ANY(pg_blocking_pids(pid))
AND query LIKE 'SELECT llm_cost FROM projects%')`, holder.Conn().PgConn().PID()).Scan(&waiting); err != nil {
			t.Fatal(err)
		}
		if waiting {
			break
		}
		select {
		case err := <-done:
			t.Fatalf("Planner start did not wait for Project cost: %v", err)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-time.After(5 * time.Millisecond):
		}
	}
	if _, err := holder.Exec(ctx, `SELECT experiment_id FROM eval_projection_queue WHERE experiment_id=$1 FOR UPDATE NOWAIT`, f.experiment.ID); err != nil {
		t.Fatalf("Planner owns the Eval queue while waiting for Project cost: %v", err)
	}
	if err := holder.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	stage, err := runs.GetStageExecution(ctx, start.StageExecutionID)
	if err != nil || stage.State != runstore.StageRunning {
		t.Fatalf("started Stage: %+v, %v", stage, err)
	}
	var sessions, events int
	if err := f.pool.QueryRow(ctx, `SELECT
(SELECT count(*) FROM planner_sessions WHERE stage_execution_id=$1),
(SELECT count(*) FROM workflow_run_events WHERE run_id=$2 AND kind='planner.started')`, start.StageExecutionID, runID).Scan(&sessions, &events); err != nil || sessions != 1 || events != 1 {
		t.Fatalf("sessions=%d started events=%d: %v", sessions, events, err)
	}
	total, _, _, err := runs.ReadLLMCost(ctx, f.scope.OwnerID, runID)
	if err != nil || total.Reports != "1" || total.UnknownReports != "1" {
		t.Fatalf("expected Planner slot: %+v, %v", total, err)
	}
}

// The dirty UPSERT takes FK KEY SHARE after the queue row. An experiment
// mutation must exclude other mutations without blocking that FK read, or it
// can hold the experiment while waiting for a queue whose owner waits for it.
func TestSharedPostgresEvalMutexAllowsRunDirtyTriggerForeignKey(t *testing.T) {
	f := newRecoveryFixture(t)
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	const runID = "dirty-trigger-run"
	f.run(t, runID, "running")
	mustTx(t, f.pool, func(s *Store) error { return f.recover(s).BindExecution(ctx, runID) })
	// Exercise the INSERT branch as well as ordinary existing-queue updates:
	// the dirty function owns first creation and must be able to check its FK.
	if _, err := f.pool.Exec(ctx, `DELETE FROM eval_projection_queue WHERE experiment_id=$1`, f.experiment.ID); err != nil {
		t.Fatal(err)
	}
	writer, err := f.pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer writer.Rollback(context.Background())
	mutex, err := f.pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer mutex.Rollback(context.Background())
	if _, err := NewTxStore(mutex, artifactpgtest.NewStorage()).locked(ctx, f.scope, f.experiment.ID); err != nil {
		t.Fatal(err)
	}
	pid := writer.Conn().PgConn().PID()
	done := make(chan error, 1)
	joined := make(chan struct{})
	go func() {
		defer close(joined)
		_, err := runstore.NewPostgresStore(writer, artifactpgtest.NewStorage()).TransitionRun(ctx, runID, runstore.RunRunning, runstore.RunFailed, runstore.Reason{Code: "fixture_failed"})
		done <- err
	}()
	defer func() { cancel(); <-joined }()
	for {
		select {
		case err := <-done:
			if err != nil {
				t.Fatal(err)
			}
			var after int64
			if err := writer.QueryRow(ctx, `SELECT revision FROM eval_projection_queue WHERE experiment_id=$1`, f.experiment.ID).Scan(&after); err != nil || after != 1 {
				t.Fatalf("first dirty revision %d: %v", after, err)
			}
			return
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-time.After(5 * time.Millisecond):
			var blocked bool
			if err := f.pool.QueryRow(ctx, `SELECT $1::integer = ANY(pg_blocking_pids($2))`, mutex.Conn().PgConn().PID(), pid).Scan(&blocked); err != nil {
				t.Fatal(err)
			}
			if blocked {
				t.Fatal("dirty trigger owns the queue but waits for the experiment mutex")
			}
		}
	}
}
