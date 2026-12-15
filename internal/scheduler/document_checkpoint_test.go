package scheduler

import (
	"errors"
	"fmt"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// Exercise the same metadata forks as Stage acceptance against real Project
// and Run scopes. The scheduler process tests cover selection and recovery.
func TestPostgresProjectDocumentCheckpoint(t *testing.T) {
	for _, seeded := range []bool{false, true} {
		t.Run(fmt.Sprintf("seeded-%t", seeded), func(t *testing.T) {
			ctx := t.Context()
			h := newRepeatHarness(t, `{"kind":"stop"}`)
			const id = "operation-run"
			if _, err := h.store.TransitionRun(ctx, id, runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"}); err != nil {
				t.Fatal(err)
			}
			repo := h.transactions.storage.Repository(h.pool)
			project, _ := h.artifacts.Project("repeat-project")
			run, _ := h.artifacts.Run(id)
			target := contracts.ArtifactRef{Namespace: "outputs", Name: "openapi"}
			c := documentCheckpoint{projectID: "repeat-project", input: "absent", output: "openapi", target: "openapi", first: true}
			previous := 0
			if seeded {
				target = contracts.ArtifactRef{Namespace: "material", Name: "source"}
				seed, err := run.Metadata(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "source"})
				if err != nil {
					t.Fatal(err)
				}
				c.input = "source"
				c.seed = &seed.Ref
				previous = 1
			}
			write := func(i int) contracts.ArtifactRef {
				t.Helper()
				a, err := run.Write(ctx, contracts.ArtifactRef{Namespace: fmt.Sprintf("pass_%d", i), Name: "openapi"}, artifacts.Payload{MediaType: "application/yaml", Data: []byte(fmt.Sprintf("version: %d", i))}, nil)
				if err != nil {
					t.Fatal(err)
				}
				return a.Ref
			}
			first := write(0)
			tx, err := h.pool.Begin(ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer tx.Rollback(ctx)
			if err = c.save(ctx, h.transactions.storage.Repository(tx), id, first); err != nil {
				t.Fatal(err)
			}
			if err = tx.Rollback(ctx); err != nil {
				t.Fatal(err)
			}
			if err = c.save(ctx, repo, id, first); err != nil {
				t.Fatal(err)
			}
			if err = c.save(ctx, repo, id, first); !errors.Is(err, artifacts.ErrArtifactConflict) {
				t.Fatalf("stale first pass = %v", err)
			}
			c.first = false
			c.seed = nil
			for i := 1; i <= 8; i++ {
				if err = c.save(ctx, repo, id, write(i)); err != nil {
					t.Fatal(err)
				}
			}
			versions, err := project.ListVersions(ctx, target, artifacts.VersionPageQuery{Limit: 20})
			if err != nil || len(versions) != previous+9 {
				t.Fatalf("history length=%d, err=%v", len(versions), err)
			}
			for i := range 9 {
				v, err := project.Read(ctx, versions[i].Ref)
				if err != nil || string(v.Payload.Data) != fmt.Sprintf("version: %d", 8-i) {
					t.Fatalf("revision %d: %v", i, err)
				}
			}
			outside, err := project.Write(ctx, target, artifacts.Payload{MediaType: "application/yaml", Data: []byte("version: manual")}, versions[0].Ref.Revision)
			if err != nil {
				t.Fatal(err)
			}
			last := write(9)
			if err = c.save(ctx, repo, id, last); !errors.Is(err, artifacts.ErrArtifactConflict) {
				t.Fatalf("overwrote concurrent edit: %v", err)
			}
			head, err := project.Metadata(ctx, target)
			if err != nil || !outside.Ref.SameExact(head.Ref) {
				t.Fatal("concurrent edit lost", err)
			}
			if _, err = run.Metadata(ctx, last); err != nil {
				t.Fatal("lost unmerged Run revision", err)
			}
		})
	}
	t.Run("isolation", func(t *testing.T) {
		projectID := "project"
		doc := resolved.WorkspaceDocument{Artifact: "seed", Target: "architecture", ProjectOutput: "likec4"}
		stage := resolved.ResolvedStage{Context: resolved.StageContext{Documents: []resolved.WorkspaceDocument{doc}}}
		w := executableWorkflow{workflow: resolved.ResolvedWorkflow{Stages: map[string]resolved.ResolvedStage{"start": stage}, EntryStage: "start"}, stage: stage, stageName: "start"}
		for _, run := range []runstore.WorkflowRun{{PublicationMode: runstore.PublicationOrdinary}, {ProjectID: &projectID, PublicationMode: runstore.PublicationAuditManaged}} {
			if _, c := documentPublication(run, w, runstore.StageExecution{}); c != nil {
				t.Fatal("non-ordinary checkpoint")
			}
		}
		stage.Context.Documents[0].ProjectOutput = ""
		if _, c := documentPublication(runstore.WorkflowRun{ProjectID: &projectID, PublicationMode: runstore.PublicationOrdinary}, w, runstore.StageExecution{}); c != nil {
			t.Fatal("unselected checkpoint")
		}
	})
}
