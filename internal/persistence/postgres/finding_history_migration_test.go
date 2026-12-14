//go:build integration

package postgres_test

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/artifacts/blob/backends/filesystem"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/jackc/pgx/v5/pgxpool"
)

// The real migrator must preserve the earliest selected version, shared bytes
// and owner fence. A missing backend or unresolved pin leaves the old graph
// and ledger atomically intact.
func TestPostgresFindingHistoryMigration(t *testing.T) {
	for _, backend := range []string{"postgresql", "filesystem"} {
		t.Run(backend, func(t *testing.T) {
			ctx := t.Context()
			pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 1 }})
			postgres.ApplyMigrationsBefore(t, pool, "finding_history")
			const project = "history-project"
			const receipt = "history-0001"
			_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{ProjectID: project, OwnerID: "purge-owner", Kind: projectstore.KindProject, Name: project, IdempotencyKey: project, RequestDigest: auditdomain.DigestBytes([]byte(project))})
			if err != nil {
				t.Fatal(err)
			}
			if _, err = pool.Exec(ctx, migrationReceiptSQL, "history", project, 1); err != nil {
				t.Fatal(err)
			}
			var path string
			storage := artifactpgtest.NewStorage()
			if backend == "filesystem" {
				path, err = filepath.EvalSymlinks(t.TempDir())
				if err != nil {
					t.Fatal(err)
				}
				fs, err := filesystem.Open(ctx, path)
				if err != nil {
					t.Fatal(err)
				}
				defer fs.Close()
				storage = artifactpgtest.NewConfigured(blob.NewRuntime(fs, nil), artifactpostgres.DefaultHistoryPolicy())
			}
			service := artifacts.NewService(storage.Repository(pool))
			scope, _ := artifacts.ProjectScope(project)
			write := func(ns, name string, value any) contracts.ExactArtifact {
				data, err := json.Marshal(value)
				if err != nil {
					t.Fatal(err)
				}
				saved, err := service.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: ns, Name: name}, artifacts.Payload{MediaType: "application/json", Data: data})
				if err != nil {
					t.Fatal(err)
				}
				return contracts.ExactContent(saved.Ref, "application/json", data)
			}
			const run = "prior-run"
			check := contracts.FindingCheck{ReceiptID: receipt, FindingID: "finding", Assertion: "prior assertion", Revision: 1}
			var earlier, other, held contracts.ExactArtifact
			for i, submission := range []string{"one", "two"} {
				mutation := auditcontract.JudgmentMutation{Schema: "contractor.audit.result-receipt.v1", Finding: &check, RequestDigest: auditdomain.DigestBytes([]byte(submission)), RunID: run, AllocationID: "allocation", StageExecutionID: "stage", LogicalAgentName: "worker", InvocationID: "invocation", SubmissionID: submission, Generations: []auditcontract.JudgmentGeneration{{ItemKey: auditcontract.ExecutionItemKey(0), FindingID: check.FindingID, Generation: uint64(i + 1)}}}
				provenance, _ := json.Marshal(mutation)
				key := "judgment/" + run + "/" + auditdomain.DeterministicID("receipt", mutation.AllocationID, mutation.InvocationID, submission)
				result := write(artifactpolicy.FindingMaterialsNamespace, "judgment-"+submission, map[string]string{"version": submission})
				record := map[string]any{"schema": auditdomain.FindingSourceHistorySchema, "kind": "judgment", "receiptId": receipt, "runId": run, "sourceCount": 0, "sourceBytes": 0, "link": auditstore.ArtifactLink{Scope: artifacts.ScopeProject, LogicalKey: key, Artifact: result, SourceProvenance: provenance}}
				held = write(artifactpolicy.FindingHistoryNamespace, auditdomain.FindingCheckHistoryName(receipt, run, key), record)
				if i == 0 {
					earlier = result
					other = write("uploads", "same-bytes", record)
				}
			}
			setHold := func(value int) {
				tag, err := pool.Exec(ctx, `UPDATE artifact_binding_revisions SET hold_count=$1 WHERE scope_kind='project' AND scope_id=$2 AND namespace=$3 AND name=$4 AND revision=$5`, value, project, held.Ref.Namespace, held.Ref.Name, *held.Ref.Revision)
				if err != nil || tag.RowsAffected() != 1 {
					t.Fatalf("hold=%d: %v", value, err)
				}
			}
			migrate := func(root string) error {
				_, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}, artifactpostgres.StageMigrationBlobs(root))
				return err
			}
			if backend == "filesystem" {
				if err = migrate(""); err == nil || !strings.Contains(err.Error(), "--artifact-blob-path") {
					t.Fatalf("missing backend: %v", err)
				}
			}
			setHold(1)
			if err = migrate(path); err == nil || !strings.Contains(err.Error(), held.Ref.Name) {
				t.Fatalf("held revision: %v", err)
			}
			var rolledBack bool
			if err = pool.QueryRow(ctx, `SELECT to_regclass('finding_source_history') IS NULL`).Scan(&rolledBack); err != nil || !rolledBack {
				t.Fatalf("partial migration %v", err)
			}
			setHold(0)
			if err = migrate(path); err != nil {
				t.Fatal(err)
			}
			if err = migrate(""); err != nil {
				t.Fatal(err)
			}
			got, producer, err := findinghistory.Baseline(ctx, pool, project, receipt, earlier.Ref)
			if err != nil || producer != run || earlier.Verify(got.Artifact) != nil {
				t.Fatalf("lost original version %v %v", got, err)
			}
			records, _, err := findinghistory.Page(ctx, pool, project, receipt, "", 65)
			if err != nil || len(records) != 2 {
				t.Fatalf("history %d: %v", len(records), err)
			}
			retained, _ := service.Project(project)
			if _, err = retained.ReadExact(ctx, other); err != nil {
				t.Fatalf("shared user bytes lost: %v", err)
			}
			var count int
			if err = pool.QueryRow(ctx, `SELECT count(*) FROM artifact_bindings WHERE scope_kind='project' AND namespace=$1`, artifactpolicy.FindingHistoryNamespace).Scan(&count); err != nil || count != 0 {
				t.Fatalf("retired bindings %d: %v", count, err)
			}
		})
	}
}

const migrationReceiptSQL = `INSERT INTO finding_proposal_receipts (
    receipt_id, proposal_id, allocation_id, runtime_agent_id,
    runtime_instance_id, stage_execution_id, logical_agent_name,
    invocation_id, submission_id, client_key, request_digest,
    run_id, owner_id, project_id,
    workflow_name, workflow_version, workflow_schema_version,
    workflow_configuration_ref, workflow_closure_digest,
    proposal_ref, proposal_digest, proposal_media_type,
    proposal_size_bytes, evidence, report_projection
, checks_projection)
SELECT $1 || '-' || lpad(n::text, 4, '0'), $1 || '-proposal-' || n, $1 || '-allocation',
       'runtime', 'instance', 'stage', 'worker', 'invocation', $1 || '-submission-' || n,
       'candidate-' || n, 'sha256:' || repeat('a', 64), $1 || '-run', 'purge-owner', $2,
       'finding-source', '1', 'contractor/v1alpha1', '{"name":"finding-source","version":"1"}'::jsonb,
       'sha256:' || repeat('b', 64),
       jsonb_build_object('namespace', 'findings', 'name', 'candidate-' || n, 'revision', 'r1'),
       'sha256:' || repeat('c', 64), 'application/json', 128, '[]'::jsonb,
       '{"description":"Test finding ' || n || '.","limitations":[],"preconditions":[],"severity_suggestion":"","standard_refs":[],"subject":null,"title":"Test finding."}', json_build_object('schema','contractor.audit.finding-checks-projection.v1','proposal_digest',('sha256:' || repeat('c', 64))::text,'size_bytes',(128)::bigint,'discarded',false,'subject',NULL,'limitations',NULL,'checks','[]'::json)
  FROM generate_series(1, $3::integer) AS n`

// An immutable retest can embed an obsolete acknowledgement in its inputs.
// Never substitute a later judgment or guess from a matching digest.
func TestPostgresFindingHistoryMigrationRejectsRetiredReference(t *testing.T) {
	const project, receipt, run = "history-project", "history-0001", "historical-retest"
	for _, tc := range []struct {
		name, record, want string
	}{
		{"immutable-baseline", auditdomain.FindingSourceHistoryName(receipt, "check-launch", run), "obsolete-revision"},
		{"wrong-identity", auditdomain.FindingSourceHistoryName(receipt, "check-launch", "other-run"), "invalid Finding identity"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
			postgres.ApplyMigrationsBefore(t, pool, "finding_history")
			_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{
				ProjectID: project, OwnerID: "purge-owner", Kind: projectstore.KindProject, Name: project, IdempotencyKey: project, RequestDigest: auditdomain.DigestBytes([]byte(project)),
			})
			if err != nil {
				t.Fatal(err)
			}
			if _, err = pool.Exec(ctx, migrationReceiptSQL, "history", project, 1); err != nil {
				t.Fatal(err)
			}
			check := contracts.FindingCheck{ReceiptID: receipt, FindingID: "finding", Revision: 1, Assertion: "prior assertion"}
			kind := "validation"
			if tc.name == "immutable-baseline" {
				kind = "retest"
				revision := "obsolete-revision"
				check.Baseline = &contracts.ArtifactRef{Namespace: artifactpolicy.FindingHistoryNamespace, Name: "obsolete", Revision: &revision}
			}
			record, err := json.Marshal(map[string]any{"schema": auditdomain.FindingSourceHistorySchema, "kind": kind, "runId": run, "receiptId": receipt, "finding": check})
			if err != nil {
				t.Fatal(err)
			}
			service := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
			scope, _ := artifacts.ProjectScope(project)
			ref, err := service.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: artifactpolicy.FindingHistoryNamespace, Name: tc.record}, artifacts.Payload{MediaType: "application/json", Data: record})
			if err != nil {
				t.Fatal(err)
			}
			if _, err = postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}); err == nil || !strings.Contains(err.Error(), tc.want) || !strings.Contains(err.Error(), tc.record) {
				t.Fatalf("imprecise conversion failure %v", err)
			}
			store, _ := service.Project(project)
			if _, err = store.ReadExact(ctx, contracts.ExactContent(ref.Ref, "application/json", record)); err != nil {
				t.Fatalf("lost original revision on failed conversion: %v", err)
			}
		})
	}
}
