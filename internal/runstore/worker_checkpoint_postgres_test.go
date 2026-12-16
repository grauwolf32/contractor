package runstore

import (
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/jackc/pgx/v5"
)

// Fill the real partial indexes with one exact private hold per Run. Only
// metadata matters to these probes. A shared version keeps this fixture small.
func TestCheckpointRecoveryCapacity(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	populateDormantRuns(t, pool)
	storage := artifactpgtest.NewStorage()
	service := artifacts.NewService(storage.Repository(pool))
	scope, _ := artifacts.RunScope("run-claim-00001")
	if _, err := service.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: "builder", Name: "seed"}, artifacts.Payload{MediaType: "text/plain", Data: []byte("seed")}); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Exec(ctx, `INSERT INTO artifact_scopes(scope_kind,scope_id)
 SELECT 'run',run_id FROM workflow_runs ON CONFLICT DO NOTHING`); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Exec(ctx, `WITH bindings AS (
 INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,retained_revisions,retained_bytes)
 SELECT 'run',run_id,'checkpoints','bulk','rev',1,0 FROM workflow_runs
 RETURNING scope_kind,scope_id,namespace,name,current_revision)
 INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id)
 SELECT scope_kind,scope_id,namespace,name,current_revision,(SELECT version_id FROM artifact_versions LIMIT 1) FROM bindings`); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Exec(ctx, `UPDATE workflow_runs SET
 input_stage_id=NULL,input_key_id=NULL,input_remaining_us=NULL,input_body=NULL,input_expires_at=NULL,
 worker_checkpoint=jsonb_build_object('source','source','holder','source','phase','uploaded','keyId','id',
 'deadlineUs',CASE WHEN run_id IN ('run-claim-00001','run-claim-00002','run-claim-00003') THEN 1 ELSE 9000000000000000 END,
 'artifact',jsonb_build_object('namespace','checkpoints','name','bulk','revision','rev'))`); err != nil {
		t.Fatal(err)
	}
	// Also check the maintenance plan when all 1,024 slots are parked.
	// Restore the original unaccepted uploads before testing their expiry.
	if _, err := pool.Exec(ctx, `UPDATE workflow_runs SET
        input_stage_id='question-'||run_id,input_expires_at=clock_timestamp()+interval '1 hour',input_remaining_us=5000000,
        input_key_id='sha256:'||repeat('a',64),input_body=repeat('a',40)::bytea,
        worker_checkpoint=worker_checkpoint || '{"phase":"holding","holdUntilUs":9000000000000000}'::jsonb`); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Exec(ctx, "VACUUM ANALYZE workflow_runs"); err != nil {
		t.Fatal(err)
	}
	claim := func(q *PostgresStore) error {
		_, err := q.ClaimExpiredAuthor(ctx, "expired", time.Minute, nil)
		return err
	}
	assertPlanUsesIndexes(t, ctx, pool, "parked authors", captureStatement(t, claim), "workflow_runs_author_hold_due_idx")
	if _, err := pool.Exec(ctx, `UPDATE workflow_runs SET
        input_stage_id=NULL,input_key_id=NULL,input_remaining_us=NULL,input_body=NULL,input_expires_at=NULL,
        worker_checkpoint=(worker_checkpoint-'holdUntilUs') || '{"phase":"uploaded"}'::jsonb`); err != nil {
		t.Fatal(err)
	}
	available := func(owner string, want bool) {
		t.Helper()
		var ok bool
		if err := pool.QueryRow(ctx, checkpointCapacitySQL, owner).Scan(&ok); err != nil || ok != want {
			t.Fatal(owner, ok, err)
		}
	}
	available("fresh", false)
	available("dormant-owner-1", false)
	// Each pass can claim only one expired generation. Skip an in-process
	// owner even when it has no live lease. Never load a dormant transcript.
	expire := func(excluded []string, want string) {
		t.Helper()
		if err := pgx.BeginFunc(ctx, pool, func(tx pgx.Tx) error {
			store := NewPostgresTxStore(tx, storage)
			id, state, err := store.ClaimExpiredWorkerUpload(ctx, "cleanup", time.Minute, excluded)
			if err != nil {
				return err
			}
			if id != want {
				t.Fatalf("claim = %q, want %q", id, want)
			}
			if id == "" {
				return nil
			}
			_, err = store.TransitionRun(ctx, id, state, RunFailed, Reason{Code: "stage_deadline_exceeded"})
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}
	expire([]string{"run-claim-00001"}, "run-claim-00002")
	available("fresh", true)
	available("dormant-owner-1", false)
	available("dormant-owner-2", true)
	expire(nil, "run-claim-00001")
	expire(nil, "run-claim-00003")
	expire(nil, "")
	var held int
	if err := pool.QueryRow(ctx, `SELECT count(*) FROM artifact_binding_revisions WHERE namespace='checkpoints' AND hold_count=1`).Scan(&held); err != nil || held != 1021 {
		t.Fatalf("remaining holds = %d, err=%v", held, err)
	}
}
