//go:build integration

package postgres_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/artifactstest"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/artifacts/blob/backends/filesystem"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5/pgxpool"
)

// One old schema holds all three private formats and unrelated material.
// A failure in the last migration must roll back both earlier conversions.
func TestPostgresProjectMaterialsCutover(t *testing.T) {
	for _, backend := range []blob.Backend{blob.Postgres, blob.Filesystem} {
		t.Run(string(backend), func(t *testing.T) {
			f := seedCutover(t, backend)
			f.verify(t, false)
			f.exec(t, `UPDATE artifact_binding_revisions SET hold_count=1 WHERE name='report-a2-p1-report.md'`)
			if _, err := f.migrate(t); err == nil || !strings.Contains(err.Error(), "000005_audit_documents.sql") {
				t.Fatalf("last migration did not block on the held report: %v", err)
			}
			f.verify(t, false)
			f.exec(t, `UPDATE artifact_binding_revisions SET hold_count=0 WHERE name='report-a2-p1-report.md'`)
			f.upgrade(t)
		})
	}
}

const (
	cutoverPage     = "{\"kind\":\"tasks\", \"entries\":[]}\n"
	cutoverWorkflow = `{"ref":{"name":"archive","version":"1"},"outputs":{"manifest":{"mediaTypes":["application/json"]},"checkpoint":{"mediaTypes":["application/json"]}}}`
)

type cutoverFixture struct {
	pool                                                    *pgxpool.Pool
	storage                                                 *artifactpostgres.Storage
	path                                                    string
	cursor                                                  string
	originals                                               []contracts.ExactArtifact
	sources                                                 []contracts.ArtifactRef
	edit, upload, evidence, history, page, machine, summary contracts.ExactArtifact
}

func (f cutoverFixture) exec(t *testing.T, sql string, args ...any) {
	t.Helper()
	if _, err := f.pool.Exec(t.Context(), sql, args...); err != nil {
		t.Fatal(err)
	}
}

func cutoverStorage(t *testing.T, path string) *artifactpostgres.Storage {
	t.Helper()
	if path == "" {
		return artifactpgtest.NewStorage()
	}
	fs, err := filesystem.Open(t.Context(), path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = fs.Close() })
	return artifactpgtest.NewConfigured(blob.NewRuntime(fs, nil), artifactpostgres.DefaultHistoryPolicy())
}

func seedCutover(t *testing.T, backend blob.Backend) cutoverFixture {
	t.Helper()
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
	postgres.ApplyMigrationsBefore(t, pool, "audit_report_pages")
	f := cutoverFixture{pool: pool}
	if backend == blob.Filesystem {
		root, err := filepath.EvalSymlinks(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		f.path = root
	}
	f.storage = cutoverStorage(t, f.path)
	projectID := "project"
	_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{
		ProjectID: projectID, OwnerID: "purge-owner", Kind: projectstore.KindProject,
		Name: "Materials", IdempotencyKey: "create", RequestDigest: auditdomain.DigestBytes([]byte(projectID)),
	})
	if err != nil {
		t.Fatal(err)
	}
	f.exec(t, migrationReceiptSQL, "history", projectID, 1)
	f.cursor = fmt.Sprintf(`{"auditRevision":2,"projectRevision":1,"phase":"executions","afterTask":0,"afterId":"","pages":1,"bytes":%d,"findings":0,"rebuilds":0,"totalPages":1,"totalBytes":%d}`, len(cutoverPage), len(cutoverPage))
	f.exec(t, `INSERT INTO audits(audit_id,owner_id,project_id,profile_name,profile_version,profile_digest,profile_snapshot,
 input_selection,baseline_snapshot,state,revision,dispatch_state,hold_state,started_at,finished_at,
 max_rounds,batch_size,max_items_per_round,max_items_total,max_submitted_runs,max_item_run_attempts,max_evidence_bytes,report_progress)
 VALUES ('report','purge-owner','project','profile','1','sha256:'||repeat('1',64),'{}','{}','{}',
 'completed',3,'closed','released',now(),now(),1,1,1,1,1,1,1000,NULL),
 ('progress','purge-owner','project','profile','1','sha256:'||repeat('1',64),'{}','{}','{}',
 'finalizing',2,'closed','released',now(),NULL,1,1,1,1,1,1,1000,$1)`, f.cursor)
	repo := f.storage.Repository(pool)
	projectScope, _ := artifacts.ProjectScope(projectID)
	// Only the old-schema fixture may seed private Project bindings directly.
	frozen := func(ns, name, media string, data []byte) contracts.ExactArtifact {
		t.Helper()
		value, err := repo.CreateFrozen(ctx, projectScope, contracts.ArtifactRef{Namespace: ns, Name: name}, artifacts.Payload{MediaType: media, Data: data})
		if err != nil {
			t.Fatal(err)
		}
		return contracts.ExactContent(value.Ref, media, data)
	}
	f.page = frozen(auditdomain.ArtifactNamespace("progress"), "report-a2-p1-page-000000.json", "application/json", []byte(cutoverPage))
	f.machine = frozen(auditdomain.ArtifactNamespace("report"), "report-a2-p1-report.json", "application/json", []byte(`{"schema":"contractor.audit.report.v3"}`))
	f.summary = frozen(auditdomain.ArtifactNamespace("report"), "report-a2-p1-report.md", "text/markdown", []byte("original summary"))
	f.evidence = frozen(artifactpolicy.FindingMaterialsNamespace, "operation-1", findinghistory.OperationMediaType, []byte(`{"schema":"contractor.operation.v1","operationId":1}`))
	for _, item := range f.links() {
		a := item.exact
		f.exec(t, `INSERT INTO audit_artifact_links(audit_id,artifact_scope,logical_key,artifact_ref,artifact_digest,media_type,size_bytes,source_provenance)
 VALUES('report','project',$1,$2::jsonb,$3,$4,$5,'{"auditRevision":2,"projectFindingRevision":1}')`, item.key, a.Ref, a.Digest, a.MediaType, a.SizeBytes)
	}
	data, err := json.Marshal(map[string]any{"schema": auditdomain.FindingSourceHistorySchema, "kind": "operations", "receiptId": "history-0001", "runId": "history-run", "operations": []contracts.ExactArtifact{f.evidence}})
	if err != nil {
		t.Fatal(err)
	}
	f.history = frozen(artifactpolicy.FindingHistoryNamespace, auditdomain.FindingSourceHistoryName("history-0001", "operations", "history-run"), "application/json", data)
	// Same name and bytes as the private page, owned independently by the user.
	service := artifacts.NewService(repo)
	project, _ := service.Project(projectID)
	copied, err := project.Write(ctx, contracts.ArtifactRef{Namespace: "uploads", Name: f.page.Ref.Name}, artifacts.Payload{MediaType: "application/json", Data: []byte(cutoverPage)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	f.upload = contracts.ExactContent(copied.Ref, "application/json", []byte(cutoverPage))

	// Store real publication edges and results from an unmarked old snapshot.
	// One output is still current, the other has a newer owner revision.
	runs := runstore.NewPostgresStore(pool, f.storage)
	_, err = runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{
		LaneClass: resolved.LaneClassModel, RunID: "prior", OwnerID: "purge-owner", ProjectID: &projectID,
		WorkflowName: "archive", WorkflowVersion: "1", WorkflowSchemaVersion: contracts.APIVersion,
		WorkflowSnapshot: json.RawMessage(cutoverWorkflow), RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err = runs.TransitionRun(ctx, "prior", runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"}); err != nil {
		t.Fatal(err)
	}
	if _, err = runs.TransitionRun(ctx, "prior", runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"}); err != nil {
		t.Fatal(err)
	}
	run, _ := service.Run("prior")
	scope, _ := artifacts.RunScope("prior")
	payload := artifacts.Payload{MediaType: "application/json", Data: []byte(cutoverPage)}
	for _, name := range []string{"manifest", "checkpoint"} {
		written, err := run.Write(ctx, contracts.ArtifactRef{Namespace: "builder", Name: name}, payload, nil)
		if err != nil {
			t.Fatal(err)
		}
		bound, err := artifactstest.BindOutput(ctx, service, "prior", name, written.Ref)
		if err != nil {
			t.Fatal(err)
		}
		f.sources = append(f.sources, bound.TargetRef)
	}
	if err := artifactstest.FreezeOutputs(ctx, service, "prior"); err != nil {
		t.Fatal(err)
	}
	for _, src := range f.sources {
		target := contracts.ArtifactRef{Namespace: "outputs", Name: src.Name}
		published, err := service.Fork(ctx, artifacts.Fork{Kind: artifacts.LineageProjectOutputPublish, Source: scope, SourceRef: src, SourceFrozen: true, Target: projectScope, TargetRef: target})
		if err != nil {
			t.Fatal(err)
		}
		_, created, err := runs.RecordRunOutputPublication(ctx, runstore.RecordRunOutputPublicationParams{RunID: "prior", ProjectID: projectID, OutputName: src.Name, Status: runstore.OutputPublicationPublished, Source: src, Target: &published.TargetRef})
		if err != nil || !created {
			t.Fatalf("publication: %v", err)
		}
		f.originals = append(f.originals, contracts.ExactContent(published.TargetRef, payload.MediaType, payload.Data))
	}
	if _, err = runs.TransitionRun(ctx, "prior", runstore.RunRunning, runstore.RunSucceeded, runstore.Reason{Code: "workflow_succeeded"}); err != nil {
		t.Fatal(err)
	}
	edited := artifacts.Payload{MediaType: "application/json", Data: []byte(`{"owner":"edited"}`)}
	updated, err := project.Write(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "manifest"}, edited, f.originals[0].Ref.Revision)
	if err != nil {
		t.Fatal(err)
	}
	f.edit = contracts.ExactContent(updated.Ref, edited.MediaType, edited.Data)
	return f
}

type cutoverLink struct {
	key   string
	exact contracts.ExactArtifact
}

func (f cutoverFixture) links() []cutoverLink {
	return []cutoverLink{{"report/machine", f.machine}, {"report/summary", f.summary}, {"evidence/retained", f.evidence}}
}

func (f cutoverFixture) migrate(t *testing.T) (postgres.MigrationResult, error) {
	return postgres.ApplyMigrations(t.Context(), f.pool, postgres.MigrationBudgets{}, artifactpostgres.StageMigrationBlobs(f.path))
}

func (f cutoverFixture) upgrade(t *testing.T) {
	t.Helper()
	result, err := f.migrate(t)
	if err != nil || len(result.AppliedVersions) < 3 || !slices.Equal(result.AppliedVersions[:3], []int64{3, 4, 5}) {
		t.Fatalf("pending migrations: %+v %v", result, err)
	}
	replay, err := postgres.ApplyMigrations(t.Context(), f.pool, postgres.MigrationBudgets{})
	if err != nil || len(replay.AppliedVersions) != 0 || replay.CurrentVersion != result.CurrentVersion {
		t.Fatalf("replayed migration: %+v %v", replay, err)
	}
	f.verify(t, true)
}

func (f cutoverFixture) verify(t *testing.T, converted bool) {
	t.Helper()
	ctx := t.Context()
	repo := f.storage.Repository(f.pool)
	service := artifacts.NewService(repo)
	project, _ := service.Project("project")
	scope, _ := artifacts.ProjectScope("project")
	for _, exact := range []contracts.ExactArtifact{f.originals[0], f.originals[1], f.edit, f.upload, f.evidence} {
		if _, err := project.ReadExact(ctx, exact); err != nil {
			t.Fatalf("Project pin %s: %v", exact.Ref.Name, err)
		}
	}
	records, err := runstore.NewPostgresStore(f.pool, f.storage).ListRunOutputPublications(ctx, "prior")
	if err != nil || len(records) != 2 {
		t.Fatalf("lost prior publications: %v", err)
	}
	run, _ := service.Run("prior")
	for i, original := range f.originals {
		source := original
		source.Ref = f.sources[i]
		if _, err := run.ReadExact(ctx, source); err != nil {
			t.Fatalf("lost original frozen Run output: %v", err)
		}
		edge, err := project.ListLineage(ctx, original.Ref, artifacts.LineagePageQuery{Limit: 2})
		if err != nil || len(edge) != 1 || edge[0].Kind != artifacts.LineageProjectOutputPublish || !edge[0].Source.SameExact(f.sources[i]) {
			t.Fatalf("lost publication lineage: %v", err)
		}
		if !slices.ContainsFunc(records, func(r runstore.RunOutputPublication) bool {
			return r.Status == runstore.OutputPublicationPublished && r.Target != nil && r.Target.SameExact(original.Ref) && r.Source.SameExact(f.sources[i])
		}) {
			t.Fatal("old publication was reclassified")
		}
		current := original
		if current.Ref.Name == "manifest" {
			current = f.edit
		}
		meta, err := project.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: original.Ref.Name})
		if err != nil || current.Verify(meta.Exact()) != nil {
			t.Fatalf("current output changed: %v", err)
		}
	}
	var bindings, revisions, logical, distinct int
	if err := f.pool.QueryRow(ctx, `SELECT (SELECT count(*) FROM artifact_bindings WHERE scope_kind='project'),
 count(*),sum(z.size_bytes),count(DISTINCT z.sha256) FROM artifact_binding_revisions r
 JOIN artifact_versions v USING(version_id) JOIN artifact_blobs z ON z.sha256=v.blob_sha256 WHERE r.scope_kind='project'`).Scan(&bindings, &revisions, &logical, &distinct); err != nil {
		t.Fatal(err)
	}
	t.Logf("converted=%t Project bindings=%d revisions=%d logical=%d distinct payloads=%d", converted, bindings, revisions, logical, distinct)
	expectedBytes := 3*len(cutoverPage) + int(f.edit.SizeBytes+f.evidence.SizeBytes)
	if !converted {
		expectedBytes += int(f.machine.SizeBytes + f.summary.SizeBytes + f.history.SizeBytes + f.page.SizeBytes)
	}
	if logical != expectedBytes {
		t.Fatalf("logical bytes %d, want %d", logical, expectedBytes)
	}
	var prior bool
	if err := f.pool.QueryRow(ctx, `SELECT (SELECT workflow_snapshot=$1::jsonb AND state='succeeded' FROM workflow_runs WHERE run_id='prior')
 AND (SELECT report_progress=$2::jsonb FROM audits WHERE audit_id='progress')
 AND (SELECT max(version)=$3 FROM contractor_schema_migrations WHERE version<=5)
 AND (to_regclass('finding_source_history') IS NOT NULL)=$4 AND (to_regclass('audit_report_pages') IS NOT NULL)=$4`, cutoverWorkflow, f.cursor, map[bool]int{false: 2, true: 5}[converted], converted).Scan(&prior); err != nil || !prior {
		t.Fatalf("snapshot, ledger or checkpoint changed: %v", err)
	}
	if !converted {
		if bindings != 8 || revisions != 9 || distinct != 6 {
			t.Fatal("unexpected old graph")
		}
		for _, exact := range []contracts.ExactArtifact{f.history, f.page, f.machine, f.summary} {
			stored, err := repo.Read(ctx, scope, exact.Ref)
			if err != nil || exact.Verify(stored.Exact()) != nil {
				t.Fatalf("lost original %s: %v", exact.Ref.Name, err)
			}
		}
		return
	}
	if bindings != 4 || revisions != 5 || distinct != 3 {
		t.Fatal("unexpected Project graph after cutover")
	}
	var page []byte
	if err := f.pool.QueryRow(ctx, `SELECT payload FROM audit_report_pages WHERE audit_id='progress' AND audit_revision=2 AND project_revision=1 AND ordinal=0`).Scan(&page); err != nil || !bytes.Equal(page, []byte(cutoverPage)) {
		t.Fatalf("private page changed: %v", err)
	}
	items, _, err := findinghistory.Page(ctx, f.pool, "project", "history-0001", "", 2)
	if err != nil || len(items) != 1 || items[0].ID != f.history.Ref.Name || len(items[0].Operations) != 1 || f.evidence.Verify(items[0].Operations[0]) != nil {
		t.Fatalf("lost Finding evidence: %v", err)
	}
	audit, _ := artifacts.AuditScope("report")
	for _, item := range f.links() {
		link, err := querystore.New(f.pool, f.storage).GetArtifactLink(ctx, "report", item.key)
		owner := artifacts.ScopeAudit
		if item.key == "evidence/retained" {
			owner = artifacts.ScopeProject
		}
		if err != nil || link.Scope != owner || item.exact.Verify(link.Artifact) != nil {
			t.Fatalf("wrong %s owner or pin: %v", item.key, err)
		}
		if owner == artifacts.ScopeAudit {
			data, err := repo.Read(ctx, audit, link.Artifact.Ref)
			if err != nil || item.exact.Verify(data.Exact()) != nil {
				t.Fatalf("private document changed: %v", err)
			}
		}
	}
}
