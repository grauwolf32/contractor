package auditservice

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/artifactstest"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditimport"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/auditstoretest"
	"github.com/grauwolf32/contractor/internal/auditstore/hookstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type collectionPilotStore func(context.Context, auditstore.CollectParams) (auditstore.CollectionReceipt, bool, error)

func (f collectionPilotStore) Collect(ctx context.Context, p auditstore.CollectParams) (auditstore.CollectionReceipt, bool, error) {
	return f(ctx, p)
}

type collectionPilotFixture struct {
	pool      *pgxpool.Pool
	storage   *artifactpostgres.Storage
	store     *auditstoretest.Store
	runs      auditimport.RunReader
	access    auditimport.ArtifactAccess
	params    auditstore.CollectParams
	snapshot  auditstore.ReconcileSnapshot
	execution auditstore.Execution // The original terminal observation survives a lost reply.
}

// Stop at the existing Collect seam, after the real importer has prepared exact
// immutable copies. Accepted judgments are deliberately part of the baseline:
// AUX-R98 does not make all importer preparation one transaction.
func newCollectionPilotFixture(t *testing.T) *collectionPilotFixture {
	t.Helper()
	f := newJudgmentFixture(t, 2, false)
	ctx := t.Context()
	config := f.pool.Config()
	config.MaxConns = 8
	pool, err := pgxpool.NewWithConfig(ctx, config)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pool.Close)
	storage := artifactpgtest.NewStorage()
	store := auditstoretest.NewStore(pool, storage)
	runs := runstore.NewPostgresStore(pool, storage)
	art := artifacts.NewService(storage.Repository(pool))
	run, err := art.Run(f.grant.RunID)
	if err != nil {
		t.Fatal(err)
	}
	var conclusions []auditcontract.Conclusion
	var members []map[string]any
	for index, task := range f.tasks {
		key := auditcontract.ExecutionItemKey(index)
		input := judgmentInput(key, "Accepted collection pilot result", fmt.Sprintf("pilot-%d", index), 0)
		if _, err := f.service.RecordJudgments(ctx, f.grant, input); err != nil {
			t.Fatal(err)
		}
		conclusions = append(conclusions, input.Items[0].Conclusion)
		members = append(members, map[string]any{"item_key": key, "task_id": task.Document.TaskID, "objective": task.Document.Objective, "evidence": []auditcontract.Material{}})
	}
	digest, err := contentdigest.CanonicalJSON(f.pinned.Workflows["inspect"])
	if err != nil {
		t.Fatal(err)
	}
	trusted, err := strictjson.Canonical(map[string]any{
		"schema": "contractor.audit.context.v1", "audit_id": f.audit.AuditID,
		"run_id": f.grant.RunID, "workflow_ref": f.pinned.Program.Workflows["inspect"].Ref,
		"workflow_digest": digest, "items": members,
	})
	if err != nil {
		t.Fatal(err)
	}
	scope, err := artifacts.RunScope(f.grant.RunID)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := art.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: "inputs", Name: "context"}, artifacts.Payload{MediaType: "application/json", Data: trusted}); err != nil {
		t.Fatal(err)
	}
	final, err := strictjson.Canonical(map[string]any{"schema": "contractor.audit.conclusions.v1", "items": conclusions})
	if err != nil {
		t.Fatal(err)
	}
	output, err := run.Write(ctx, contracts.ArtifactRef{Namespace: f.grant.Namespace, Name: "result"}, artifacts.Payload{MediaType: "application/json", Data: final}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := artifactstest.BindOutput(ctx, art, f.grant.RunID, "result", output.Ref); err != nil {
		t.Fatal(err)
	}
	if err := artifactstest.FreezeOutputs(ctx, art, f.grant.RunID); err != nil {
		t.Fatal(err)
	}
	if _, err := runs.TransitionRun(ctx, f.grant.RunID, runstore.RunRunning, runstore.RunSucceeded, runstore.Reason{Code: "completed"}); err != nil {
		t.Fatal(err)
	}
	cursor, err := runs.GetRunEventCursor(ctx, f.grant.RunID)
	if err != nil {
		t.Fatal(err)
	}
	execution, err := store.ObserveTerminal(ctx, auditstore.ObserveTerminalParams{Claim: f.claim, ExecutionID: f.execution.ExecutionID, RunID: f.grant.RunID, Generation: cursor.Generation, Sequence: uint64(cursor.Sequence)})
	if err != nil {
		t.Fatal(err)
	}
	audit, err := store.Get(ctx, "owner", f.audit.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	access, err := auditimport.NewArtifactAccess(art, hookstore.NewClaimedArtifacts(pool, storage))
	if err != nil {
		t.Fatal(err)
	}
	h := &collectionPilotFixture{pool: pool, storage: storage, store: store, runs: runs, access: access, snapshot: auditstore.ReconcileSnapshot{Audit: audit}, execution: execution}
	cut := errors.New("stop after durable collection preparation")
	collector := h.importer(t, collectionPilotStore(func(_ context.Context, p auditstore.CollectParams) (auditstore.CollectionReceipt, bool, error) {
		h.params = p
		return auditstore.CollectionReceipt{}, false, cut
	}))
	if changed, err := collector.Collect(ctx, f.claim, h.snapshot, execution); changed || !errors.Is(err, cut) {
		t.Fatalf("preparation cut: changed=%t err=%v", changed, err)
	}
	if len(h.params.Tasks) != 2 || len(h.params.Retained) == 0 || h.params.Disposition != auditstore.CollectionAccepted {
		t.Fatalf("incomplete real importer preparation: %+v", h.params)
	}
	h.assertPrepared(t)
	return h
}

func (h *collectionPilotFixture) importer(t *testing.T, store auditimport.Store) *auditimport.Importer {
	t.Helper()
	collector, err := auditimport.New(store, h.store, h.runs, h.access)
	if err != nil {
		t.Fatal(err)
	}
	return collector
}

func (h *collectionPilotFixture) assertPrepared(t *testing.T) {
	t.Helper()
	for _, link := range h.params.Retained {
		data, err := h.access.ReadAuditExact(t.Context(), h.params.Claim.AuditID, link.Artifact)
		if err != nil || int64(len(data)) != link.Artifact.SizeBytes {
			t.Fatalf("retained exact bytes: %s %v", link.LogicalKey, err)
		}
	}
}

// Capture whole logical rows, including counters, events, links and timestamps.
// These bounded fixture tables have one Audit and two members. Preparation
// artifacts are read separately because they intentionally outlive rollback.
func (h *collectionPilotFixture) logicalState(t *testing.T, db persistencepostgres.DBTX) []string {
	t.Helper()
	var state []string
	for _, query := range []string{
		`SELECT to_jsonb(a)::text FROM audits a WHERE audit_id=$1`,
		`SELECT jsonb_agg(to_jsonb(e) ORDER BY execution_id)::text FROM audit_executions e WHERE audit_id=$1`,
		`SELECT jsonb_agg(to_jsonb(m) ORDER BY execution_item_id)::text FROM audit_execution_items m WHERE audit_id=$1`,
		`SELECT jsonb_agg(to_jsonb(t) ORDER BY task_id)::text FROM audit_tasks t WHERE audit_id=$1`,
		`SELECT COALESCE(jsonb_agg(to_jsonb(l) ORDER BY logical_key),'[]')::text FROM audit_artifact_links l WHERE audit_id=$1`,
		`SELECT COALESCE(jsonb_agg(to_jsonb(e) ORDER BY sequence_number),'[]')::text FROM audit_events e WHERE audit_id=$1`,
	} {
		var value string
		if err := db.QueryRow(t.Context(), query, h.params.Claim.AuditID).Scan(&value); err != nil {
			t.Fatal(err)
		}
		state = append(state, value)
	}
	return state
}

func (h *collectionPilotFixture) unchanged(t *testing.T, before []string) {
	t.Helper()
	after := h.logicalState(t, h.pool)
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("logical collection changed unexpectedly\nbefore=%v\nafter=%v", before, after)
	}
}

func (h *collectionPilotFixture) begin(t *testing.T) pgx.Tx {
	t.Helper()
	tx, err := h.pool.Begin(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = tx.Rollback(context.Background()) })
	return tx
}

func (h *collectionPilotFixture) waitBlocked(t *testing.T, ctx context.Context, waiter, holder pgx.Tx, done <-chan struct{}) {
	t.Helper()
	tick := time.NewTicker(5 * time.Millisecond)
	defer tick.Stop()
	for {
		var blocked bool
		if err := h.pool.QueryRow(ctx, `SELECT $2::int = ANY(pg_blocking_pids($1::int))`, waiter.Conn().PgConn().PID(), holder.Conn().PgConn().PID()).Scan(&blocked); err != nil {
			t.Fatal(err)
		}
		if blocked {
			return
		}
		select {
		case <-done:
			t.Fatal("contender finished before waiting for the held collection")
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-tick.C:
		}
	}
}
