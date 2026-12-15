package runstore

import (
	"encoding/json"
	"errors"
	"github.com/jackc/pgx/v5/pgxpool"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
)

func populateDormantRuns(t *testing.T, pool *pgxpool.Pool) {
	t.Helper()
	ctx := t.Context()
	snapshot, err := json.Marshal(runtimeconfigtest.BuiltInRunSnapshot())
	if err != nil {
		t.Fatal(err)
	}
	loadWithoutLifecycleEvents(t, ctx, pool, "workflow_runs", "workflow_runs_capture_lifecycle_event", strings.ReplaceAll(populateClaimQueueSQL, "owner-", "dormant-owner-"), snapshot, 1024, 32)
	_, err = pool.Exec(ctx, `UPDATE workflow_runs SET state='running',started_at=created_at,scheduler_lane_class='tool',
 scheduler_claim_id=NULL,scheduler_claimed_at=NULL,scheduler_claim_expires_at=NULL,
 input_stage_id='question-'||run_id,input_expires_at=clock_timestamp()+interval '1 hour',input_remaining_us=5000000,
 input_key_id='sha256:'||repeat('a',64),input_body=repeat('a',40)::bytea WHERE run_id LIKE 'run-claim-%'`)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = pool.Exec(ctx, "VACUUM ANALYZE workflow_runs"); err != nil {
		t.Fatal(err)
	}
}

func TestHumanInputDormantIndexAndBounds(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	populateDormantRuns(t, pool)
	capacity := func(owner string, want bool) {
		t.Helper()
		var available bool
		if err := pool.QueryRow(ctx, inputCapacitySQL, owner).Scan(&available); err != nil || available != want {
			t.Fatal("capacity", owner, available, err)
		}
	}
	capacity("new-owner", false)
	store := NewPostgresStore(pool, nil)
	claim := func(store *PostgresStore) error {
		_, err := store.ClaimRunnableRun(ctx, "claim", time.Minute, nil, resolved.LaneClassTool)
		return err
	}
	if err := claim(store); !errors.Is(err, ErrNoWork) {
		t.Fatal("claimed dormant Run", err)
	}
	assertPlanUsesIndexes(t, ctx, pool, "sleeping Runs", captureStatement(t, claim), "workflow_runs_input_due_idx", "workflow_runs_claim_idx", "workflow_runs_deferred_claim_idx")
	if _, err := pool.Exec(ctx, `UPDATE workflow_runs SET input_expires_at=clock_timestamp()-interval '1 second' WHERE run_id='run-claim-00001'`); err != nil {
		t.Fatal(err)
	}
	if err := claim(store); err != nil {
		t.Fatal("missed expiry", err)
	}
	if _, err := store.RequestRunCancellation(ctx, "run-claim-00001", WorkflowRunCancellation{Code: CancellationUserRequested, RequestedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	capacity("new-owner", true)
	capacity("dormant-owner-1", true)
	capacity("dormant-owner-2", false)
}
