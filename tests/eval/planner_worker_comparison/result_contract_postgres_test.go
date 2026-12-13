package plannerworkercomparison_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

// A generic successful write means the exact bytes were saved. The owning
// candidate validator separately checks every selected optional reference.
func TestPostgresComparisonAcceptsStructuredLedgerWithoutWeakeningResult(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
	if _, err := persistencepostgres.ApplyMigrations(ctx, pool, persistencepostgres.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	storage := artifactpgtest.NewStorage()
	const runID = "run-ledger-contract"
	_, err := runstoretest.CreateRun(ctx, runstore.NewPostgresStore(pool, storage), runstore.CreateRunParams{
		LaneClass: resolved.LaneClassModel, RunID: runID, OwnerID: "owner",
		WorkflowName: "ledger-contract", WorkflowVersion: "1",
		WorkflowSchemaVersion: contracts.APIVersion,
		WorkflowSnapshot:      json.RawMessage(`{"ref":{"name":"ledger-contract","version":"1"}}`),
		RuntimeConfig:         runtimeconfigtest.BuiltInRunSnapshot(),
	})
	if err != nil {
		t.Fatal(err)
	}
	service := artifacts.NewService(storage.Repository(pool))
	scope, err := service.Run(runID)
	if err != nil {
		t.Fatal(err)
	}
	inspector, err := planner.NewArtifactServiceInspector(service)
	if err != nil {
		t.Fatal(err)
	}
	write := func(name, media string) contracts.ArtifactRef {
		t.Helper()
		written, err := scope.Write(ctx, contracts.ArtifactRef{Namespace: "builder", Name: name}, artifacts.Payload{MediaType: media, Data: []byte(`{"saved":true}`)}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return written.Ref
	}
	result := write("result", "application/json")
	progress := write("progress", "application/json")
	candidate := stageresult.StageContentResult{APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "done", Artifacts: map[string]contracts.ArtifactRef{"result": result, "progress": progress}}
	snapshot := comparisonCatalog(t)
	_, source, _, _ := runtime.Caller(0)
	raw, err := os.ReadFile(filepath.Join(filepath.Dir(source), "protocol.json"))
	if err != nil {
		t.Fatal(err)
	}
	var protocol struct {
		StudyConfigVersion string `json:"studyConfigVersion"`
	}
	if err := json.Unmarshal(raw, &protocol); err != nil {
		t.Fatal(err)
	}
	for _, arm := range []string{"streamline-summary", "passthrough-compaction"} {
		t.Run(arm, func(t *testing.T) {
			old, err := snapshot.Workflow("planner-worker-eval-" + arm + "@2")
			if err != nil {
				t.Fatal(err)
			}
			if rejected := planner.ValidateCandidate(ctx, runID, old.Stages["analyze"].Result.Artifacts, candidate, inspector); rejected == nil || rejected.Code != "result_contract_violation" || !strings.Contains(rejected.Message, `"progress"`) {
				t.Fatalf("old contract must reproduce the observed rejection: %v", rejected)
			}
			current, err := snapshot.Workflow("planner-worker-eval-" + arm + "@" + protocol.StudyConfigVersion)
			if err != nil {
				t.Fatal(err)
			}
			contract := current.Stages["analyze"].Result.Artifacts
			if rejected := planner.ValidateCandidate(ctx, runID, contract, candidate, inspector); rejected != nil {
				t.Fatalf("supported JSON ledger rejected: %v", rejected)
			}
			plain := write("plain-"+arm, "text/plain")
			plainCandidate := candidate.Clone()
			plainCandidate.Artifacts["progress"] = plain
			if rejected := planner.ValidateCandidate(ctx, runID, contract, plainCandidate, inspector); rejected != nil {
				t.Fatalf("supported plain ledger rejected: %v", rejected)
			}
			unsupported := write("unsupported-"+arm, "application/octet-stream")
			bad := candidate.Clone()
			bad.Artifacts["progress"] = unsupported
			if rejected := planner.ValidateCandidate(ctx, runID, contract, bad, inspector); rejected == nil || rejected.Code != "result_contract_violation" {
				t.Fatal("unsupported optional MIME was accepted")
			}
			bad = candidate.Clone()
			delete(bad.Artifacts, "result")
			if rejected := planner.ValidateCandidate(ctx, runID, contract, bad, inspector); rejected == nil || rejected.Code != "result_contract_violation" {
				t.Fatal("missing required result was accepted")
			}
			bad = candidate.Clone()
			bad.Artifacts["result"] = plain
			if rejected := planner.ValidateCandidate(ctx, runID, contract, bad, inspector); rejected == nil || rejected.Code != "result_contract_violation" {
				t.Fatal("wrong-format required result was accepted")
			}
		})
	}
	metadata, err := scope.Metadata(ctx, result)
	if err != nil || metadata.Ref.Revision == nil || *metadata.Ref.Revision != *result.Revision {
		t.Fatal("validation changed the original required result revision")
	}
}
