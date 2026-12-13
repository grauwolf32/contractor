//go:build integration

package findingintake

import (
	"errors"
	"fmt"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestPostgresOperationHistorySurvivesRunAndKeepsFactIdentity(t *testing.T) {
	ctx := t.Context()
	pool := isolatedFindingPool(t, ctx)
	storage := artifactpgtest.NewStorage()
	const owner, project, invocation = "op-owner", "op-project", "op-invocation"
	_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{OwnerID: owner, ProjectID: project, Kind: projectstore.KindProject, Name: project, IdempotencyKey: project, RequestDigest: auditdomain.DigestBytes([]byte(project))})
	if err != nil {
		t.Fatal(err)
	}
	grant := quotaSubmissionGrant(t, ctx, pool, owner, project, "op-run")
	store := artifacts.NewService(storage.Repository(pool))
	run, _ := store.Run(grant.RunID)
	intake, err := New(pool, storage)
	if err != nil {
		t.Fatal(err)
	}
	write := func(name, media, body string) contracts.ArtifactRef {
		t.Helper()
		saved, err := run.Write(ctx, contracts.ArtifactRef{Namespace: grant.Namespace, Name: name}, artifacts.Payload{MediaType: media, Data: []byte(body)}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return saved.Ref
	}
	materials := []contracts.ArtifactRef{}
	for i := range MaxFactEvidenceRefs {
		name := fmt.Sprintf("document-%d", i)
		materials = append(materials, write(name, "text/plain", name))
	}
	body := func(n int) string {
		return fmt.Sprintf(`{"allocationId":%q,"arguments":{},"durationUs":5,"invocationId":%q,"operationId":%d,"result":{},"schema":"contractor.operation.v1","startedAt":"2026-12-13T00:00:00Z","tool":"read_artifact","toolset":"run-artifacts@1"}`, grant.AllocationID, invocation, n)
	}
	save := func(n int) contracts.ArtifactRef {
		raw := body(n)
		return write(operationName(grant.AllocationID, invocation, auditdomain.DigestBytes([]byte(raw))), operationMediaType, raw)
	}
	first, second := save(1), save(2)
	submit := func(key string, op contracts.ArtifactRef) Submission {
		input := testSubmission(invocation, key, materials)
		input.Proposal.SeveritySuggestion = "informational"
		input.OperationRefs = []contracts.ArtifactRef{op}
		return input
	}
	bad := write(operationName(grant.AllocationID, "another", auditdomain.DigestBytes([]byte(body(3)))), operationMediaType, body(3))
	if _, _, err := intake.Submit(ctx, grant, submit("one", bad)); !errors.Is(err, ErrInvalid) {
		t.Fatalf("accepted foreign invocation: %v", err)
	}
	receipts := make([]Receipt, 0, 3)
	for i, op := range []contracts.ArtifactRef{first, second, first} {
		input := submit([]string{"one", "two", "three"}[i], op)
		got, replayed, err := intake.Submit(ctx, grant, input)
		if err != nil || replayed || got.FindingID == nil || len(got.ProjectEvidence) != MaxFactEvidenceRefs {
			t.Fatalf("submit %d: %v", i, err)
		}
		if i > 0 && *got.FindingID != *receipts[0].FindingID {
			t.Fatal("execution identity changed grouping")
		}
		if i > 0 {
			for j, material := range got.ProjectEvidence {
				if !material.Ref.SameExact(receipts[0].ProjectEvidence[j].Ref) {
					t.Fatalf("duplicate retained material for source %d", j)
				}
			}
		}
		receipts = append(receipts, got)
	}
	if _, _, err := intake.Submit(ctx, grant, submit("one", second)); !errors.Is(err, ErrConflict) {
		t.Fatalf("different operation replayed: %v", err)
	}
	runs := runstore.NewPostgresStore(pool, storage)
	if err := runs.MarkStageAllocationReleased(ctx, grant.AllocationID); err != nil {
		t.Fatal(err)
	}
	if _, err := runs.TransitionRun(ctx, grant.RunID, runstore.RunRunning, runstore.RunFailed, runstore.Reason{Code: "fixture_finished"}); err != nil {
		t.Fatal(err)
	}
	if err := deleteRun(ctx, pool, owner, grant.RunID); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := intake.Submit(ctx, grant, submit("one", first)); !ok || err != nil {
		t.Fatalf("replay after deletion: %v", err)
	}
	retained, _ := store.Project(project)
	var original contracts.ArtifactRef
	for i, receipt := range receipts {
		for j, exact := range receipt.ProjectEvidence {
			item, err := retained.ReadExact(ctx, exact)
			if err != nil || string(item.Payload.Data) != fmt.Sprintf("document-%d", j) {
				t.Fatalf("missing shared material %d after Run deletion: %v", j, err)
			}
		}
		page, err := intake.ListProjectSourceHistory(ctx, owner, project, receipt.ReceiptID, "", 2, nil)
		if err != nil || len(page.Items) != 1 || !page.Items[0].Frozen {
			t.Fatalf("history count %d: %v", len(page.Items), err)
		}
		index, err := retained.Read(ctx, page.Items[0].Ref)
		if err != nil {
			t.Fatal(err)
		}
		var history operationHistory
		if strictjson.Decode(index.Payload.Data, &history) != nil || history.ReceiptID != receipt.ReceiptID || len(history.Operations) != 1 {
			t.Fatal("missing operation link")
		}
		ref := history.Operations[0]
		if i == 0 {
			original = ref.Ref
		} else if original.SameExact(ref.Ref) != (i == 2) {
			t.Fatal("wrong version reuse")
		}
		record, err := retained.ReadExact(ctx, ref)
		if err != nil || string(record.Payload.Data) != body(1+i%2) {
			t.Fatalf("retained operation %d: %v", i, err)
		}
	}
}
