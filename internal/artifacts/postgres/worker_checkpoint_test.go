package postgres_test

import (
	"encoding/json"
	"errors"
	"testing"

	. "github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestWorkerCheckpointArtifactRefPrivateHold(t *testing.T) {
	ctx := t.Context()
	pool := isolatedArtifactPool(t, ctx)
	storage := testBlobStorage(t, ctx, pool)
	createArtifactRun(t, ctx, pool, "run-private", true)
	service := NewService(storage.Repository(pool))
	ordinary, _ := service.Run("run-private")
	binding := contracts.CheckpointBinding("run-private", "producer")
	payload := Payload{MediaType: "application/octet-stream", Data: []byte("sealed")}
	receipt, err := service.CreateFrozen(ctx, mustRunScope(t, "run-private"), binding, payload)
	if err != nil {
		t.Fatal(err)
	}
	ref := receipt.Ref
	for _, r := range []ArtifactRef{binding, ref} {
		if _, err := ordinary.Read(ctx, r); !errors.Is(err, ErrArtifactNotFound) {
			t.Fatal("read", err)
		}
		if _, err := ordinary.Metadata(ctx, r); !errors.Is(err, ErrArtifactNotFound) {
			t.Fatal("metadata", err)
		}
		if _, err := ordinary.Write(ctx, binding, payload, r.Revision); !errors.Is(err, ErrReservedNamespace) {
			t.Fatal("write", err)
		}
	}
	if _, err := ordinary.DescribeForkRevisions(ctx, binding.Namespace, []string{binding.Name}, "input"); !errors.Is(err, ErrArtifactNotFound) {
		t.Fatal("fork", err)
	}
	if _, err := ordinary.DescribeForkSources(ctx, binding.Namespace, []string{binding.Name}, "input"); !errors.Is(err, ErrArtifactNotFound) {
		t.Fatal("source", err)
	}
	if _, err := ordinary.ListVersions(ctx, binding, VersionPageQuery{Limit: 1}); !errors.Is(err, ErrArtifactNotFound) {
		t.Fatal("history", err)
	}
	if _, err := ordinary.ReadPrefixBatch(ctx, binding.Namespace, "conversation", 1); !errors.Is(err, ErrArtifactNotFound) {
		t.Fatal("batch", err)
	}
	if _, err := ordinary.ListPrefix(ctx, binding.Namespace, "conversation", 1); !errors.Is(err, ErrArtifactNotFound) {
		t.Fatal("prefix", err)
	}
	if _, err := ordinary.Write(ctx, ArtifactRef{Namespace: "reports", Name: "visible"}, payload, nil); err != nil {
		t.Fatal(err)
	}
	for _, visible := range []bool{false, true} {
		page, err := ordinary.ListRefs(ctx, RefPageQuery{Limit: 1, ModelVisible: visible})
		if err != nil || len(page.Refs) != 1 || page.Refs[0].Name != "visible" || page.More {
			t.Fatal("ref page", err)
		}
	}
	page, err := ordinary.ListMetadata(ctx, BindingPageQuery{Limit: 1})
	if err != nil || len(page) != 1 || page[0].Ref.Name != "visible" {
		t.Fatal("metadata page", err)
	}
	assign := func(phase string, r ArtifactRef) error {
		value, _ := json.Marshal(map[string]any{"phase": phase, "source": "producer", "holder": "producer", "artifact": r, "keyId": "id", "deadlineUs": 100})
		_, err := pool.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=$1 WHERE run_id='run-private'`, value)
		return err
	}
	missing := ref.Clone()
	*missing.Revision = "not-created"
	if err := assign("uploaded", missing); err == nil {
		t.Fatal("accepted missing revision")
	}
	for _, phase := range []string{"uploaded", "accepted", "waiting", "resume", "resume"} {
		if err := assign(phase, ref); err != nil {
			t.Fatal(err)
		}
		var count int
		if err := pool.QueryRow(ctx, `SELECT hold_count FROM artifact_binding_revisions WHERE scope_id='run-private' AND namespace=$1`, ref.Namespace).Scan(&count); err != nil || count != 1 {
			t.Fatal("wrong hold", count, err)
		}
	}
	if _, err := pool.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=NULL WHERE run_id='run-private'`); err != nil {
		t.Fatal(err)
	}
}
