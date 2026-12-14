package scheduler

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// The first transaction either commits or rolls back while the competing
// production operation waits on its actual database lock. No elapsed-time
// window stands in for proof that the second operation reached the boundary.
func TestPostgresAdmissionPilotOwnerRace(t *testing.T) {
	for _, command := range []string{"pause", "cancel"} {
		for _, admissionFirst := range []bool{false, true} {
			for _, commit := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/admissionFirst=%t/commit=%t", command, admissionFirst, commit), func(t *testing.T) {
					ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
					defer cancel()
					h := newDeferredPlacementHarness(t, ctx, nil)
					if _, err := h.pool.Exec(ctx, `UPDATE workflow_runs SET state='pending',started_at=NULL,state_reason_code='awaiting_admission' WHERE run_id='run-1'`); err != nil {
						t.Fatal(err)
					}
					h.workers.allocator.reserveError = controlplane.ErrInsufficientCapacity
					if worked, err := h.scheduler.RunOnce(ctx); !worked || !errors.Is(err, ErrDeferred) {
						t.Fatalf("prepare pending Stage: %v %v", worked, err)
					}
					stage, err := h.store.GetActiveStageExecution(ctx, "run-1")
					if err != nil || stage.AdmittedAt != nil {
						t.Fatalf("pending Stage: %+v %v", stage, err)
					}
					claim := fixtureClaim(t, ctx, h.pool, "run-1")
					admitCtx, stopAdmission := context.WithCancel(claim)
					defer stopAdmission()
					admission := make(chan error, 1)
					startAdmission := func() {
						go func() {
							_, err := h.scheduler.persistence.AdmitStage(admitCtx, "run-1", stage.StageExecutionID)
							admission <- err
						}()
					}
					owner := func(store *runstore.PostgresStore) error {
						if command == "pause" {
							_, err := store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: "user-1", Paused: true})
							return err
						}
						_, err := store.RequestRunCancellation(ctx, "run-1", runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: time.Now().UTC()})
						return err
					}
					held, err := h.pool.Begin(ctx)
					if err != nil {
						t.Fatal(err)
					}
					defer func() { _ = held.Rollback(context.Background()) }()
					var admissionErr error
					if !admissionFirst {
						if err := owner(runstore.NewPostgresStore(held, artifactpgtest.NewStorage())); err != nil {
							t.Fatal(err)
						}
						startAdmission()
						awaitAdmissionPilotBlock(t, ctx, h.pool, held.Conn().PgConn().PID())
						if commit {
							err = held.Commit(ctx)
						} else {
							err = held.Rollback(ctx)
						}
						if err != nil {
							t.Fatal(err)
						}
						admissionErr = awaitValue(t, ctx, admission, "admission after owner transaction")
					} else {
						// RowShare from LockStageState can pass; RowExclusive for
						// MarkStageAdmitted waits with the Run and owner locks held.
						if _, err := held.Exec(ctx, `LOCK TABLE stage_executions IN SHARE MODE`); err != nil {
							t.Fatal(err)
						}
						startAdmission()
						admissionPID := awaitAdmissionPilotBlock(t, ctx, h.pool, held.Conn().PgConn().PID())
						ownerDone := make(chan error, 1)
						go func() { ownerDone <- owner(h.store) }()
						awaitAdmissionPilotBlock(t, ctx, h.pool, admissionPID)
						if !commit {
							stopAdmission()
							admissionErr = awaitValue(t, ctx, admission, "cancelled admission transaction")
						}
						if err := held.Rollback(ctx); err != nil {
							t.Fatal(err)
						}
						if commit {
							admissionErr = awaitValue(t, ctx, admission, "committed admission transaction")
						}
						if err := awaitValue(t, ctx, ownerDone, "owner after admission"); err != nil {
							t.Fatal(err)
						}
					}
					wantAdmission := (admissionFirst && commit) || (!admissionFirst && !commit)
					if (admissionErr == nil) != wantAdmission {
						t.Fatalf("admission error=%v, want admitted=%t", admissionErr, wantAdmission)
					}
					if !admissionFirst && commit {
						wantErr := runstore.ErrQueuePaused
						if command == "cancel" {
							wantErr = runstore.ErrConflict
						}
						if !errors.Is(admissionErr, wantErr) {
							t.Fatalf("owner winner error=%v, want %v", admissionErr, wantErr)
						}
					}
					current, err := h.store.GetStageExecution(ctx, stage.StageExecutionID)
					if err != nil || (current.AdmittedAt != nil) != wantAdmission || current.Attempt != stage.Attempt {
						t.Fatalf("admission durable state: %+v %v", current, err)
					}
					run, err := h.store.GetRun(ctx, "run-1")
					wantState := runstore.RunPending
					if wantAdmission {
						wantState = runstore.RunRunning
					}
					ownerCommitted := admissionFirst || commit
					if command == "cancel" && ownerCommitted {
						wantState = runstore.RunCancelling
					}
					if err != nil || run.State != wantState || (run.StartedAt != nil) != wantAdmission {
						t.Fatalf("Run after race: %+v %v; want %s, started=%t", run, err, wantState, wantAdmission)
					}
					control, err := h.store.GetOwnerQueueControl(ctx, "user-1")
					if err != nil || control.Paused != (command == "pause" && ownerCommitted) {
						t.Fatalf("owner outcome: %+v %v", control, err)
					}
					if wantAdmission && command == "pause" {
						replayed, err := h.scheduler.persistence.AdmitStage(claim, "run-1", stage.StageExecutionID)
						if err != nil || replayed.AdmittedAt == nil || !replayed.AdmittedAt.Equal(*current.AdmittedAt) {
							t.Fatalf("replay changed first admission: %+v %v", replayed, err)
						}
					}
				})
			}
		}
	}
}

func awaitAdmissionPilotBlock(t *testing.T, ctx context.Context, pool *pgxpool.Pool, blocker uint32) uint32 {
	t.Helper()
	for {
		var pid uint32
		err := pool.QueryRow(ctx, `SELECT pid FROM pg_stat_activity WHERE $1::int=ANY(pg_blocking_pids(pid)) AND backend_type='client backend' ORDER BY pid LIMIT 1`, blocker).Scan(&pid)
		if err == nil {
			return pid
		}
		if !errors.Is(err, pgx.ErrNoRows) {
			t.Fatal(err)
		}
		select {
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-time.After(time.Millisecond):
		}
	}
}

// PostgreSQL commits are distinct from applying limits to the supervisor.
// An uncommitted/rolled-back increase is invisible; a committed increase is
// discovered without a wake and is also read before a fresh Scheduler starts.
func TestPostgresAdmissionPilotSettingsCommitRefreshAndRestart(t *testing.T) {
	for _, commit := range []bool{false, true} {
		t.Run(fmt.Sprintf("commit=%t", commit), func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
			defer cancel()
			pool := isolatedSchedulerPool(t, ctx)
			store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
			for _, id := range []string{"run-refresh-1", "run-refresh-2", "run-refresh-3"} {
				createRunningPoolRun(t, ctx, store, id, loadSchedulerWorkflow(t), map[string]string{"objective": "hold lane"})
			}
			settings := settingsstore.NewPostgresStore(pool)
			lanes := newPostgresLaneBlockingStore(store)
			rounds, clock := newRoundSettings(settings), newManualPollClock()
			scheduler := newPostgresSupervisor(t, pool, lanes, rounds, clock)
			lanes.observeLaneStarts(scheduler)
			runCtx, stop := context.WithCancel(ctx)
			defer stop()
			done := make(chan error, 1)
			go func() { done <- scheduler.Run(runCtx) }()
			awaitValue(t, ctx, lanes.claimed, "initial lane")
			tx, err := pool.Begin(ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = tx.Rollback(context.Background()) }()
			if _, err := settingsstore.NewPostgresStore(tx).UpdateSchedulerSettings(ctx, settingsstore.UpdateSchedulerSettingsParams{ModelLimits: settingsstore.ModelLimits{"*": 2}, CatalogDigest: settingsstore.CatalogFreeDigest, MaxConcurrentToolRuns: 2, ExpectedRevision: 1}); err != nil {
				t.Fatal(err)
			}
			completePollRound(t, ctx, clock, rounds, lanes)
			assertNoClaim(t, lanes, "uncommitted increase")
			if commit {
				err = tx.Commit(ctx)
			} else {
				err = tx.Rollback(ctx)
			}
			if err != nil {
				t.Fatal(err)
			}
			completePollRound(t, ctx, clock, rounds, lanes)
			if commit {
				awaitValue(t, ctx, lanes.claimed, "periodic refresh without wake")
			} else {
				assertNoClaim(t, lanes, "rolled-back increase")
			}
			stop()
			if err := awaitValue(t, ctx, done, "first Scheduler shutdown"); err != nil {
				t.Fatal(err)
			}
			lanes = newPostgresLaneBlockingStore(store)
			rounds, clock = newRoundSettings(settings), newManualPollClock()
			scheduler = newPostgresSupervisor(t, pool, lanes, rounds, clock)
			lanes.observeLaneStarts(scheduler)
			runCtx, stop = context.WithCancel(ctx)
			defer stop()
			go func() { done <- scheduler.Run(runCtx) }()
			want := 1
			if commit {
				want = 2
			}
			for range want {
				awaitValue(t, ctx, lanes.claimed, "restart lane")
			}
			completePollRound(t, ctx, clock, rounds, lanes)
			assertNoClaim(t, lanes, "restart exceeded committed size")
			stop()
			if err := awaitValue(t, ctx, done, "restarted Scheduler shutdown"); err != nil {
				t.Fatal(err)
			}
			if active, maximum := lanes.counts(); active != 0 || maximum != want {
				t.Fatalf("restart claims active=%d maximum=%d, want 0/%d", active, maximum, want)
			}
		})
	}
}

// A real failed PostgreSQL settings read stops replacement lanes, without
// cancelling the lane already running. The manual clock controls every poll.
func TestPostgresAdmissionPilotRefreshFailureDrains(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	for _, id := range []string{"run-outage-1", "run-outage-2"} {
		createRunningPoolRun(t, ctx, store, id, loadSchedulerWorkflow(t), map[string]string{"objective": "hold lane"})
	}
	lanes := newPostgresLaneBlockingStore(store)
	rounds, clock := newRoundSettings(settingsstore.NewPostgresStore(pool)), newManualPollClock()
	scheduler := newPostgresSupervisor(t, pool, lanes, rounds, clock)
	lanes.observeLaneStarts(scheduler)
	runCtx, stop := context.WithCancel(ctx)
	defer stop()
	done := make(chan error, 1)
	go func() { done <- scheduler.Run(runCtx) }()
	first := awaitValue(t, ctx, lanes.claimed, "lane before settings outage")
	// Only this test's isolated schema is affected; ordinary Run persistence
	// remains available, so lane drain and claim release use real PostgreSQL.
	if _, err := pool.Exec(ctx, `ALTER TABLE scheduler_settings RENAME TO scheduler_settings_unavailable`); err != nil {
		t.Fatal(err)
	}
	completePollRound(t, ctx, clock, rounds, lanes)
	if active, _ := lanes.counts(); active != 1 {
		t.Fatalf("settings failure cancelled the active lane: %d", active)
	}
	lanes.unblock(first)
	lanes.waitReleased(t, ctx, 1)
	completePollRound(t, ctx, clock, rounds, lanes)
	assertNoClaim(t, lanes, "replacement while settings reads fail")
	if _, err := pool.Exec(ctx, `ALTER TABLE scheduler_settings_unavailable RENAME TO scheduler_settings`); err != nil {
		t.Fatal(err)
	}
	completePollRound(t, ctx, clock, rounds, lanes)
	second := awaitValue(t, ctx, lanes.claimed, "replacement after settings recovery")
	if second == first {
		t.Fatalf("recovery reclaimed the finished Run %s", first)
	}
	stop()
	if err := awaitValue(t, ctx, done, "settings recovery shutdown"); err != nil {
		t.Fatal(err)
	}
}

// The production maintenance monitor runs four independent release operations
// despite Queue Pause and both semantic lane limits being one. Their durable
// release markers must commit while admission stays paused.
func TestPostgresAdmissionPilotMaintenanceOutsidePausedLanePools(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	f := newPacedTerminalRelease(t, ctx, terminalReleaseRecoveryConcurrency)
	settings := settingsstore.NewPostgresStore(f.h.pool)
	one := 1
	if _, err := settings.UpdateSchedulerSettings(ctx, settingsstore.UpdateSchedulerSettingsParams{
		ModelLimits: settingsstore.ModelLimits{"*": 1}, CatalogDigest: settingsstore.CatalogFreeDigest, MaxConcurrentToolRuns: one, ExpectedRevision: 1,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.h.store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: "user-1", Paused: true}); err != nil {
		t.Fatal(err)
	}
	for attempt := 1; attempt <= terminalReleaseRecoveryConcurrency; attempt++ {
		f.paced.set(historicalAttemptID(attempt), pacedBlocked)
	}
	stop, done := f.startMonitor(ctx)
	defer f.stopMonitor(stop, done)
	for range terminalReleaseRecoveryConcurrency {
		awaitValue(t, ctx, f.paced.entered, "release while paused")
	}
	if active := f.paced.inFlight(); active != terminalReleaseRecoveryConcurrency {
		t.Fatalf("maintenance operations=%d, want %d independently of semantic limits", active, terminalReleaseRecoveryConcurrency)
	}
	for attempt := 1; attempt <= terminalReleaseRecoveryConcurrency; attempt++ {
		f.paced.finish(historicalAttemptID(attempt), nil)
	}
	for range terminalReleaseRecoveryConcurrency {
		id := awaitValue(t, ctx, f.paced.released, "durable paused release")
		rows, err := f.h.store.ListStageAllocations(ctx, id)
		if err != nil || len(rows) != 1 || rows[0].ReleaseCompletedAt == nil {
			t.Fatalf("release %s: %+v %v", id, rows, err)
		}
	}
	control, err := f.h.store.GetOwnerQueueControl(ctx, "user-1")
	if err != nil || !control.Paused {
		t.Fatalf("maintenance changed queue control: %+v %v", control, err)
	}
}
