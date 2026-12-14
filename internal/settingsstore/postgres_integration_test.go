//go:build integration

package settingsstore

import (
	"context"
	"errors"
	"os"
	"reflect"
	"sync"
	"testing"
	"time"

	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

func TestPostgresSchedulerSettingsSeedCASRestartAndFailClosed(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool, reopen := isolatedSettingsPool(t, ctx, databaseURL)
	store := NewPostgresStore(pool)

	initial, err := store.GetSchedulerSettings(ctx)
	if err != nil || initial.ModelLimits["*"] != 1 || initial.MaxConcurrentToolRuns != 2 || initial.Revision != 1 ||
		initial.UpdatedAt.IsZero() || initial.UpdatedAt.Location() != time.UTC {
		t.Fatalf("initial Scheduler settings = (%+v, %v)", initial, err)
	}
	unchanged, err := store.UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
		ModelLimits: ModelLimits{"*": 1}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: 2, ExpectedRevision: initial.Revision,
	})
	if err != nil || !reflect.DeepEqual(unchanged, initial) {
		t.Fatalf("no-op Scheduler settings replacement = (%+v, %v), want %+v", unchanged, err, initial)
	}

	for _, statement := range []string{
		`UPDATE scheduler_settings SET model_limits = '{"*":0}', revision = 2 WHERE singleton = true`,
		`UPDATE scheduler_settings SET max_concurrent_tool_runs = 0, revision = 2 WHERE singleton = true`,
		`UPDATE scheduler_settings SET max_concurrent_tool_runs = 33, revision = 2 WHERE singleton = true`,
		`UPDATE scheduler_settings SET revision = 2, updated_at = clock_timestamp() WHERE singleton = true`,
		`UPDATE scheduler_settings SET revision = 18446744073709551616 WHERE singleton = true`,
		`DELETE FROM scheduler_settings WHERE singleton = true`,
	} {
		if _, err := pool.Exec(ctx, statement); persistencepostgres.SQLState(err) != persistencepostgres.SQLStateCheckViolation {
			t.Fatalf("invalid direct mutation %q: error = %v", statement, err)
		}
	}

	start := make(chan struct{})
	results := make([]SchedulerSettings, 2)
	errorsByCall := make([]error, 2)
	var wait sync.WaitGroup
	for index, value := range []int{2, 3} {
		wait.Add(1)
		go func(index, value int) {
			defer wait.Done()
			<-start
			results[index], errorsByCall[index] = store.UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
				ModelLimits: ModelLimits{"*": value}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: 2, ExpectedRevision: initial.Revision,
			})
		}(index, value)
	}
	close(start)
	wait.Wait()
	winners := 0
	preconditions := 0
	var committed SchedulerSettings
	for index, callErr := range errorsByCall {
		if callErr == nil {
			winners++
			committed = results[index]
		} else if errors.Is(callErr, ErrPrecondition) {
			preconditions++
		} else {
			t.Fatalf("concurrent update %d: %v", index, callErr)
		}
	}
	if winners != 1 || preconditions != 1 || committed.Revision != 2 ||
		committed.UpdatedAt.Before(initial.UpdatedAt) || committed.UpdatedAt.Equal(initial.UpdatedAt) {
		t.Fatalf("concurrent results = %+v / %v", results, errorsByCall)
	}

	restartedPool := reopen(t, ctx)
	defer restartedPool.Close()
	restarted, err := NewPostgresStore(restartedPool).GetSchedulerSettings(ctx)
	if err != nil || !reflect.DeepEqual(restarted, committed) {
		t.Fatalf("restarted Scheduler settings = (%+v, %v), want %+v", restarted, err, committed)
	}
	if _, err := store.UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
		ModelLimits: ModelLimits{"*": committed.ModelLimits["*"]}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: 2, ExpectedRevision: initial.Revision,
	}); !errors.Is(err, ErrPrecondition) {
		t.Fatalf("stale Scheduler settings update error = %v", err)
	}

	if _, err := pool.Exec(ctx, `ALTER TABLE scheduler_settings DISABLE TRIGGER scheduler_settings_protect_mutation`); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Exec(ctx, `DELETE FROM scheduler_settings WHERE singleton = true`); err != nil {
		t.Fatal(err)
	}
	if _, err := store.GetSchedulerSettings(ctx); !errors.Is(err, ErrInvariant) {
		t.Fatalf("missing singleton read error = %v", err)
	}
	if err := pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error {
		_, err := NewPostgresTxStore(tx).LockSchedulerSettings(ctx)
		return err
	}); !errors.Is(err, ErrInvariant) {
		t.Fatalf("missing singleton lock error = %v", err)
	}
}

// TestPostgresSchedulerSettingsToolLanes checks that a complete replacement
// can retain maxConcurrentToolRuns, that changing only it is one revision, that
// a stale revision is a precondition failure for it too, and that a restart
// reads both values (LIM-OPS-34, SCH-R137).
func TestPostgresSchedulerSettingsToolLanes(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool, reopen := isolatedSettingsPool(t, ctx, databaseURL)
	store := NewPostgresStore(pool)
	five, six := 5, 6

	kept, err := store.UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
		ModelLimits: ModelLimits{"*": 3}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: 2, ExpectedRevision: 1,
	})
	if err != nil || kept.ModelLimits["*"] != 3 || kept.MaxConcurrentToolRuns != 2 || kept.Revision != 2 {
		t.Fatalf("update without tool lanes = (%+v, %v)", kept, err)
	}
	changed, err := store.UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
		ModelLimits: ModelLimits{"*": 3}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: five, ExpectedRevision: kept.Revision,
	})
	if err != nil || changed.ModelLimits["*"] != 3 || changed.MaxConcurrentToolRuns != 5 || changed.Revision != 3 ||
		!changed.UpdatedAt.After(kept.UpdatedAt) {
		t.Fatalf("update of only tool lanes = (%+v, %v)", changed, err)
	}
	unchanged, err := store.UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
		ModelLimits: ModelLimits{"*": 3}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: five, ExpectedRevision: changed.Revision,
	})
	if err != nil || !reflect.DeepEqual(unchanged, changed) {
		t.Fatalf("no-op update = (%+v, %v), want %+v", unchanged, err, changed)
	}
	if _, err := store.UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
		ModelLimits: ModelLimits{"*": 3}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: six, ExpectedRevision: kept.Revision,
	}); !errors.Is(err, ErrPrecondition) {
		t.Fatalf("stale tool-lane update error = %v", err)
	}
	if _, err := store.UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
		ModelLimits: ModelLimits{"*": 3}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: five, ExpectedRevision: kept.Revision,
	}); !errors.Is(err, ErrPrecondition) {
		t.Fatalf("stale update repeating the stored values: error = %v", err)
	}

	restartedPool := reopen(t, ctx)
	defer restartedPool.Close()
	restarted, err := NewPostgresStore(restartedPool).GetSchedulerSettings(ctx)
	if err != nil || !reflect.DeepEqual(restarted, changed) {
		t.Fatalf("restarted Scheduler settings = (%+v, %v), want %+v", restarted, err, changed)
	}
	if err := pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error {
		locked, err := NewPostgresTxStore(tx).LockSchedulerSettings(ctx)
		if err == nil && !reflect.DeepEqual(locked, changed) {
			t.Errorf("locked Scheduler settings = %+v, want %+v", locked, changed)
		}
		return err
	}); err != nil {
		t.Fatal(err)
	}
}

// TestPostgresSchedulerSettingsLockOrdersAChange checks the order an Audit
// dispatch reservation relies on (AUX-R6): a change waits for the transaction
// that locked the settings row, and a transaction that locks the row after a
// change committed reads the changed value.
func TestPostgresSchedulerSettingsLockOrdersAChange(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool, _ := isolatedSettingsPool(t, ctx, databaseURL)

	locker, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = locker.Rollback(context.Background()) }()
	locked, err := NewPostgresTxStore(locker).LockSchedulerSettings(ctx)
	if err != nil || locked.ModelLimits["*"] != 1 || locked.Revision != 1 {
		t.Fatalf("locked Scheduler settings = (%+v, %v)", locked, err)
	}

	updater, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer updater.Release()
	var updaterPID int
	if err := updater.QueryRow(ctx, `SELECT pg_backend_pid()`).Scan(&updaterPID); err != nil {
		t.Fatal(err)
	}
	type updateResult struct {
		settings SchedulerSettings
		err      error
	}
	updated := make(chan updateResult, 1)
	go func() {
		settings, err := NewPostgresStore(updater).UpdateSchedulerSettings(ctx, UpdateSchedulerSettingsParams{
			ModelLimits: ModelLimits{"*": 4}, CatalogDigest: CatalogFreeDigest, MaxConcurrentToolRuns: 2, ExpectedRevision: locked.Revision,
		})
		updated <- updateResult{settings: settings, err: err}
	}()
	for waiting := false; !waiting; {
		select {
		case result := <-updated:
			t.Fatalf("settings change committed while the row was locked: (%+v, %v)", result.settings, result.err)
		case <-ctx.Done():
			t.Fatal("settings change never waited for the locked row")
		case <-time.After(10 * time.Millisecond):
		}
		var waitEventType *string
		if err := pool.QueryRow(ctx, `
SELECT wait_event_type FROM pg_stat_activity WHERE pid = $1`, updaterPID).Scan(&waitEventType); err != nil {
			t.Fatal(err)
		}
		waiting = waitEventType != nil && *waitEventType == "Lock"
	}
	if err := locker.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	result := <-updated
	if result.err != nil || result.settings.ModelLimits["*"] != 4 || result.settings.Revision != 2 {
		t.Fatalf("settings change after the lock = (%+v, %v)", result.settings, result.err)
	}

	if err := pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error {
		relocked, err := NewPostgresTxStore(tx).LockSchedulerSettings(ctx)
		if err == nil && !reflect.DeepEqual(relocked, result.settings) {
			t.Errorf("lock after the change = %+v, want %+v", relocked, result.settings)
		}
		return err
	}); err != nil {
		t.Fatal(err)
	}
}
