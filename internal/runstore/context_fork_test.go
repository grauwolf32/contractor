package runstore

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

func TestConversationForkExcerpts(t *testing.T) {
	rev := "exact"
	pins := StageContextSnapshot{Artifacts: map[string]PinnedContextArtifact{"material": {Required: true, Artifact: &contracts.ArtifactRef{Namespace: "inputs", Name: "source", Revision: &rev}}}}
	e := checkpointEnvelope{Fork: true, ToolCalls: 1, Events: []json.RawMessage{
		json.RawMessage(`{"author":"user","content":{"parts":[{"text":"private"}]}}`),
		json.RawMessage(`{"author":"contractor_worker","content":{"parts":[{"function_call":{"id":"call","name":"read_input","args":{}}}]}}`),
		json.RawMessage(`{"author":"contractor_worker","content":{"parts":[{"function_response":{"id":"call","name":"read_input","response":{"artifact":{"namespace":"inputs","name":"source","revision":"exact"},"text":"shared","operationId":4}}}]}}`),
	}}
	texts, err := forkExcerpts(e, pins)
	if err != nil || len(texts) != 1 || texts[0] != "shared" {
		t.Fatal("projection", err)
	}
	original := string(e.Events[2])
	for _, key := range []string{"exact", "inputs", "source", "read_input", "call", "text"} {
		e.Events[2] = json.RawMessage(strings.Replace(original, key, "other", 1))
		if _, err = forkExcerpts(e, pins); err == nil {
			t.Fatalf("accepted modified %s", key)
		}
	}
}

func TestConversationForkReaders(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	storage := artifactpgtest.NewStorage()
	store := NewPostgresStore(pool, storage)
	const run = "fork-run"
	createTestRun(t, ctx, store, run)
	if _, err := admitTestRun(ctx, store, run); err != nil {
		t.Fatal(err)
	}
	storeTestRunInput(t, ctx, pool, run, "source")
	if _, err := store.ClaimRunnableRun(ctx, "claim-fork", time.Hour, nil, resolved.LaneClassModel); err != nil {
		t.Fatal(err)
	}
	scope, _ := artifacts.RunScope(run)
	h := WorkerCheckpointHold{Fork: &resolved.ForkStep{Count: 8, Resume: true}, Source: "first", Holder: "first", Phase: "uploaded", Allocation: "owner", Invocation: "inv", Digest: strings.Repeat("a", 71), KeyID: strings.Repeat("b", 71), DeadlineUS: 1}
	persist := func(tx pgx.Tx) error { return NewPostgresTxStore(tx, storage).saveCheckpointHold(ctx, run, h) }
	if err := pg.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		v, err := storage.TxRepository(tx).CreateTemporary(ctx, scope, contracts.CheckpointBinding(run, h.Source), artifacts.Payload{MediaType: "application/octet-stream", Data: []byte("protected")})
		if err != nil {
			return err
		}
		h.Artifact = v.Ref
		return persist(tx)
	}); err != nil {
		t.Fatal(err)
	}
	check := func(want int) {
		t.Helper()
		var held int
		var closed bool
		if err := pool.QueryRow(ctx, `SELECT hold_count,closed_at IS NOT NULL FROM artifact_binding_revisions WHERE scope_id=$1 AND namespace='checkpoints' AND temporary`, run).Scan(&held, &closed); err != nil || held != want || closed != (want == 0) {
			t.Fatalf("holds %d, closed %v, want %d %v", held, closed, want, err)
		}
	}
	check(1)
	h.Phase = "accepted"
	for _, position := range []int{0, 1, 1, 2, 3} {
		h.Fork.Position = position
		if position > 0 {
			h.Holder = "reader"
		}
		if position > 1 && len(h.ForkRevisions) < position-1 {
			h.ForkRevisions = append(h.ForkRevisions, "result")
		}
		if err := pg.InTx(ctx, pool, pgx.TxOptions{}, persist); err != nil {
			t.Fatal(err)
		}
		check(9 - max(0, position-1))
	}
	if _, err := store.RequestRunCancellation(ctx, run, WorkflowRunCancellation{Code: CancellationUserRequested, RequestedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	check(0)
}
