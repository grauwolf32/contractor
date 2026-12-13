package runstore

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"

	"github.com/grauwolf32/contractor/internal/contracts"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
)

func TestAuditCompletionPostgresOrdinaryOmissionAndSpoofedAuthority(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	pool := isolatedRunStorePool(t, ctx)
	runs := NewPostgresStore(pool, artifactpgtest.NewStorage())
	run := createTestRun(t, ctx, runs, "ordinary-completion")
	if run.AuditCompletion != nil {
		t.Fatal("ordinary creation invented completion")
	}
	loaded, err := NewPostgresStore(pool, artifactpgtest.NewStorage()).GetRun(ctx, run.RunID)
	if err != nil || loaded.AuditCompletion != nil {
		t.Fatal("ordinary omission changed on recovery", err)
	}
	task := "context-r1"
	completion := AuditCompletionSnapshot{Stage: "check", Agent: "checker", Contract: contracts.WorkerCompletionContract{
		Kind: contracts.AuditCheckResultsV1, Context: contracts.ArtifactRef{Namespace: "inputs", Name: "context", Revision: &task}, ResultArtifact: contracts.ArtifactRef{Namespace: "check", Name: "result"}}}
	if err := runs.SetAuditCompletion(ctx, run.RunID, completion); !errors.Is(err, ErrConflict) {
		t.Fatal("ordinary Run gained authority", err)
	}
	completion.Finding = &contracts.FindingCheck{FindingID: "item", Revision: 1, ReceiptID: "receipt", Assertion: "check"}
	if err := runs.SetAuditCompletion(ctx, run.RunID, completion); !errors.Is(err, ErrInvalid) {
		t.Fatalf("ordinary Run without Project accepted completion: %v", err)
	}
	_, err = pool.Exec(ctx, `UPDATE workflow_runs SET audit_completion = '{"stage":"check","agent":"checker","contract":{"kind":"audit-check-results@1"}}'::jsonb WHERE run_id = $1`, run.RunID)
	if persistencepostgres.SQLState(err) != persistencepostgres.SQLStateCheckViolation {
		t.Fatal("ordinary SQL authority injection accepted", err)
	}
}

func TestCompletionAssociation(t *testing.T) {
	id, key, project, rev := "audit", "submission", "project", "revision"
	managed := WorkflowRun{PublicationMode: PublicationAuditManaged, AuditExecutionID: &id, AuditSubmissionKey: &key}
	ordinary := WorkflowRun{PublicationMode: PublicationOrdinary, ProjectID: &project}
	contract := AuditCompletionSnapshot{Stage: "check", Agent: "owner", Contract: contracts.WorkerCompletionContract{
		Kind: contracts.AuditCheckResultsV1, Context: contracts.ArtifactRef{Namespace: "inputs", Name: "context", Revision: &rev}, ResultArtifact: contracts.ArtifactRef{Namespace: "owner", Name: "result"},
	}}
	finding := contract
	finding.Finding = &contracts.FindingCheck{FindingID: "item", Revision: 1, ReceiptID: "receipt", Assertion: "check"}
	for _, tc := range []struct {
		name       string
		run        WorkflowRun
		completion *AuditCompletionSnapshot
		valid      bool
	}{
		{"ordinary", ordinary, nil, true}, {"child", managed, nil, true}, {"managed", managed, &contract, true},
		{"project", ordinary, &finding, true}, {"mixed", managed, &finding, false}, {"no child", ordinary, &contract, false},
		{"unlinked", WorkflowRun{PublicationMode: PublicationAuditManaged}, nil, false},
		{"partial", WorkflowRun{PublicationMode: PublicationOrdinary, AuditSubmissionKey: &key}, nil, false},
		{"no project", WorkflowRun{PublicationMode: PublicationOrdinary}, &finding, false}, {"unknown", WorkflowRun{}, nil, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.run.AuditCompletion = tc.completion
			if err := tc.run.ValidateCompletionAssociation(); (err == nil) != tc.valid {
				t.Fatalf("valid=%t, error=%v", tc.valid, err)
			}
		})
	}
}
