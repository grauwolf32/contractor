package projectsitemap

import (
	"bytes"
	"encoding/json"
	"errors"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/artifactstest"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	postgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/rundeletion"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// The first Run has a selected context with one frozen attachment. Passing
// that JSON document as an ordinary input must not import its nested refs.
func checkSnapshotInputIsolation(t *testing.T, pool *pgxpool.Pool, access AllocationAccess, saved artifacts.ReadResult, source contracts.ArtifactRef) {
	t.Helper()
	ctx := t.Context()
	policy, err := artifactpostgres.NewHistoryPolicy(2, artifactpostgres.DefaultHistoryMaxBytes)
	if err != nil {
		t.Fatal(err)
	}
	storage := artifactpgtest.NewConfigured(artifactpgtest.NewRuntime(), policy)
	service := NewService(pool, storage)
	stores := artifacts.NewService(storage.Repository(pool))
	output, err := artifactstest.BindOutput(ctx, stores, access.RunID, "selection", saved.Ref)
	if err != nil {
		t.Fatal(err)
	}
	if err := artifactstest.FreezeOutputs(ctx, stores, access.RunID); err != nil {
		t.Fatal(err)
	}
	run, _ := artifacts.RunScope(access.RunID)
	project, _ := artifacts.ProjectScope(access.ProjectID)
	publication, err := stores.Fork(ctx, artifacts.Fork{
		Kind: artifacts.LineageProjectOutputPublish, Source: run, SourceRef: output.TargetRef, SourceFrozen: true,
		Target: project, TargetRef: contracts.ArtifactRef{Namespace: "outputs", Name: "selection"},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Both later maps still contain the selected group. A lost revision must
	// therefore fail even if substituting the current map would look plausible.
	owner := Authority{OwnerID: access.OwnerID, ProjectID: access.ProjectID, SourceID: OwnerSourceID, Kind: "manual"}
	advance := func(previous contracts.ArtifactRef, name string) contracts.ArtifactRef {
		t.Helper()
		next, err := service.Mutate(ctx, owner, name, Mutation{
			Operation: "declare", ExpectedRevision: *previous.Revision, Method: "GET", URL: "https://example.test/" + name,
		})
		if err != nil {
			t.Fatal(err)
		}
		return next.Ref
	}
	unheld := advance(source, "intermediate")
	latest := advance(unheld, "latest")
	if _, err := readSitemap(service, ctx, access.ProjectID, *unheld.Revision); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("unheld map was not evicted: %v", err)
	}

	const recipient = "review"
	createSitemapRun(t, ctx, pool, recipient)
	local := materializeSnapshotInput(t, pool, storage, recipient, publication.TargetRef)
	reader, _ := stores.Run(recipient)
	got, err := reader.ReadExact(ctx, local)
	if err != nil || got.Payload.MediaType != SnapshotMediaType || !bytes.Equal(got.Payload.Data, saved.Payload.Data) {
		t.Fatalf("published selection changed between Run scopes: %v", err)
	}
	var document snapshotDocument
	if err := json.Unmarshal(got.Payload.Data, &document); err != nil {
		t.Fatal(err)
	}
	if !document.Source.SameExact(source) || document.Selection.Revision != *source.Revision || len(document.Inputs) != 1 ||
		len(document.Document.Groups) != 1 || document.Document.Groups[0].Route != "/declared" {
		t.Fatal("snapshot lost its original selection")
	}
	refs, err := reader.ListRefs(ctx, artifacts.RefPageQuery{Limit: 2})
	if err != nil || refs.More || len(refs.Refs) != 1 || refs.Refs[0].Namespace != "inputs" || refs.Refs[0].Name != "document" {
		t.Fatalf("unexpected recipient bindings: %+v %v", refs, err)
	}
	if _, err := reader.ReadExact(ctx, document.Inputs[0]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("a reference inside the JSON exposed an attachment in another Run: %v", err)
	}
	if _, err := readSitemap(service, ctx, access.ProjectID, document.Selection.Revision); err != nil {
		t.Fatalf("snapshot did not protect its source: %v", err)
	}
	missing := document.Selection
	missing.Revision = *unheld.Revision
	if _, err := service.SnapshotAllocation(ctx, access, "lost-revision", missing); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("evicted selection did not fail as unavailable: %v", err)
	}

	// The publication and the recipient keep the document, not a recursive
	// hold on the producer's files or on the historical map it referenced.
	purgeSitemapFixtureRun(t, pool, storage, access.RunID)
	advance(latest, "after-purge")
	if _, err := readSitemap(service, ctx, access.ProjectID, document.Selection.Revision); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("the producer's map hold outlived its Run: %v", err)
	}
	producer, _ := stores.Run(access.RunID)
	if _, err := producer.ReadExact(ctx, document.Inputs[0]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("the attachment survived its Run: %v", err)
	}
	projectStore, _ := stores.Project(access.ProjectID)
	published, err := projectStore.Read(ctx, publication.TargetRef)
	if err != nil || !bytes.Equal(published.Payload.Data, saved.Payload.Data) {
		t.Fatalf("producer deletion changed the Project document: %v", err)
	}
	if _, err := reader.ReadExact(ctx, local); err != nil {
		t.Fatalf("producer deletion changed the recipient document: %v", err)
	}
}

func materializeSnapshotInput(t *testing.T, pool *pgxpool.Pool, storage *artifactpostgres.Storage, recipient string, ref contracts.ArtifactRef) contracts.ExactArtifact {
	t.Helper()
	ctx := t.Context()
	project, _ := artifacts.ProjectScope("project")
	var local contracts.ExactArtifact
	err := postgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		txStores := artifacts.NewService(storage.TxRepository(tx))
		authority := artifacts.MaterialAuthority{OwnerID: "owner", ProjectID: "project"}
		checked, err := txStores.CheckInputMaterials(ctx, authority, []artifacts.MaterialInput{{
			Source: project, Ref: ref, Name: "document", Required: true, MediaTypes: []string{SnapshotMediaType},
		}}, nil)
		if err != nil {
			return err
		}
		prepared, err := txStores.MaterializeInputs(ctx, recipient, checked)
		if err == nil {
			local = prepared.Inputs["document"]
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return local
}

func purgeSitemapFixtureRun(t *testing.T, pool *pgxpool.Pool, storage *artifactpostgres.Storage, runID string) {
	t.Helper()
	ctx := t.Context()
	runs := runstore.NewPostgresStore(pool, storage)
	states := []runstore.WorkflowRunState{runstore.RunInitializing, runstore.RunPending, runstore.RunRunning, runstore.RunSucceeded}
	for i, state := range states[1:] {
		if _, err := runs.TransitionRun(ctx, runID, states[i], state, runstore.Reason{Code: "fixture-complete"}); err != nil {
			t.Fatal(err)
		}
	}
	if err := rundeletion.New(pool, storage).DeleteReleasedTerminalRun(ctx, "owner", runID); err != nil {
		t.Fatal(err)
	}
}
