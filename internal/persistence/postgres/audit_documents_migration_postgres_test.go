package postgres_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/artifacts/blob/backends/filesystem"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditservice"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/auditstoretest"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/findingexport"
	"github.com/grauwolf32/contractor/internal/findingexport/sarif"
	"github.com/grauwolf32/contractor/internal/findingintake"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
)

func TestPostgresAuditDocumentMigration(t *testing.T) {
	for _, backend := range []string{"postgresql", "filesystem"} {
		t.Run(backend, func(t *testing.T) {
			ctx := t.Context()
			pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
			postgres.ApplyMigrationsBefore(t, pool, "audit_documents")
			must := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			exec := func(q string, args ...any) {
				t.Helper()
				_, err := pool.Exec(ctx, q, args...)
				must(err)
			}
			path, err := filepath.EvalSymlinks(t.TempDir())
			must(err)
			fs, err := filesystem.Open(ctx, path)
			must(err)
			t.Cleanup(func() { _ = fs.Close() })
			storage := artifactpgtest.NewStorage()
			if backend == "filesystem" {
				storage = artifactpgtest.NewConfigured(blob.NewRuntime(fs, nil), artifactpostgres.DefaultHistoryPolicy())
			}

			exec(`INSERT INTO projects(project_id,owner_id,kind,name,request_idempotency_key,request_digest)
 VALUES ('project','owner','project','docs','create','sha256:'||repeat('1',64))`)
			machineData := []byte(`{"schema":"contractor.audit.report.v3"}`)
			revision := "assertion-pin"
			source := contracts.MaterialDescriptor{ScopeKind: "audit", ScopeID: "audit", Ref: contracts.ArtifactRef{Namespace: "inputs", Name: "assertion-source", Revision: &revision}, MediaType: "application/json", Digest: contentdigest.Bytes(machineData), SizeBytes: int64(len(machineData))}
			exec(`INSERT INTO audits(audit_id,owner_id,project_id,profile_name,profile_version,profile_digest,profile_snapshot,
 input_selection,baseline_snapshot,state,revision,dispatch_state,hold_state,started_at,finished_at,
 max_rounds,batch_size,max_items_per_round,max_items_total,max_submitted_runs,max_item_run_attempts,max_evidence_bytes)
 VALUES ('audit','owner','project','profile','1','sha256:'||repeat('1',64),'{}','{}',jsonb_build_object('initial_assertions',jsonb_build_object('source',$1::jsonb)),
 'completed',3,'closed','released',now(),now(),1,1,1,1,1,1,1000)`, source)
			exec(`INSERT INTO audit_controller_claims(audit_id) VALUES ('audit')`)
			namespace := auditdomain.ArtifactNamespace("audit")
			project, _ := artifacts.ProjectScope("project")
			audit, _ := artifacts.AuditScope("audit")
			// Seed the previous schema directly. The new trusted writer already
			// rejects every reserved Project namespace, even on an earlier schema.
			repository := storage.Repository(pool)
			write := func(name, media string, data []byte) contracts.ExactArtifact {
				t.Helper()
				written, err := repository.CreateFrozen(ctx, project, contracts.ArtifactRef{Namespace: namespace, Name: name}, artifacts.Payload{MediaType: media, Data: data})
				must(err)
				return contracts.ExactContent(written.Ref, media, data)
			}
			machine := write("report-a2-p1-report.json", "application/json", machineData)
			summary := write("report-a2-p1-report.md", "text/markdown", []byte("original summary"))
			shared, err := repository.CreateFrozen(ctx, project, contracts.ArtifactRef{Namespace: "evidence", Name: "independent"}, artifacts.Payload{MediaType: machine.MediaType, Data: machineData})
			must(err)
			link := func(key string, exact contracts.ExactArtifact) {
				exec(`INSERT INTO audit_artifact_links(audit_id,artifact_scope,logical_key,artifact_ref,artifact_digest,media_type,size_bytes,source_provenance)
 VALUES('audit','project',$1,$2::jsonb,$3,$4,$5,'{"auditRevision":2,"projectFindingRevision":1}')`, key, exact.Ref, exact.Digest, exact.MediaType, exact.SizeBytes)
			}
			exec(`INSERT INTO artifact_scopes(scope_kind,scope_id) VALUES('audit','audit')`)
			exec(`INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id)
 SELECT 'audit','audit','inputs','assertion-source',$1,version_id FROM artifact_binding_revisions WHERE name=$2`, revision, machine.Ref.Name)
			exec(`INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,frozen,retained_revisions,retained_bytes)
 VALUES ('audit','audit','inputs','assertion-source',$1,true,1,$2)`, revision, len(machineData))
			exec(`INSERT INTO audit_artifact_links(audit_id,artifact_scope,logical_key,artifact_ref,artifact_digest,media_type,size_bytes,source_provenance)
 VALUES('audit','project','assertion-source',$1::jsonb,$2,$3,$4,jsonb_build_object('source',$5::jsonb))`, source.Ref, source.Digest, source.MediaType, source.SizeBytes, source)
			link("report/machine", machine)
			migrate := func(root string) error {
				_, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}, fixtureAllocation, artifactpostgres.StageMigrationBlobs(root))
				return err
			}
			blocked := func(root, reason string) {
				t.Helper()
				if err := migrate(root); err == nil {
					t.Fatalf("accepted %s", reason)
				}
				var rolledBack bool
				must(pool.QueryRow(ctx, `SELECT NOT EXISTS(SELECT FROM contractor_schema_migrations WHERE name LIKE '%_audit_documents.sql')
 AND (SELECT count(*)=1 FROM artifact_bindings WHERE scope_kind='audit')
 AND NOT EXISTS (SELECT FROM audit_artifact_links WHERE artifact_scope='audit')`).Scan(&rolledBack))
				if !rolledBack {
					t.Fatalf("partial cutover after %s", reason)
				}
			}
			blocked(path, "unlinked report summary")
			link("report/summary", summary)
			exec(`UPDATE artifact_binding_revisions SET hold_count=1 WHERE name=$1`, machine.Ref.Name)
			blocked(path, "held generation")
			exec(`UPDATE artifact_binding_revisions SET hold_count=0 WHERE name=$1`, machine.Ref.Name)

			request := findingexport.Request{ClientKey: "old-export", Format: "sarif", Profile: "generic", Findings: []findingexport.Selection{}}
			snapshot, err := findingexport.NewSnapshot("audit", request, time.Unix(550, 0))
			must(err)
			original, err := findingexport.EncodeSnapshot(snapshot)
			must(err)
			rendered, diagnostics, err := sarif.Render(snapshot)
			must(err)
			diagnosticData, err := findingexport.EncodeDiagnostics(diagnostics)
			must(err)
			// The current renderer cannot re-render this captured version. Its
			// snapshot digest still binds the exact old SARIF to its selected input.
			snapshot.ExporterVersion = "1.0.0"
			old, err := findingexport.EncodeSnapshot(snapshot)
			must(err)
			if _, _, err = sarif.Render(snapshot); err == nil {
				t.Fatal("fixture renderer did not change")
			}
			rendered = bytes.ReplaceAll(rendered, []byte(contentdigest.Bytes(original)), []byte(contentdigest.Bytes(old)))
			key, err := strictjson.Canonical([]string{"audit", request.ClientKey})
			must(err)
			id := fmt.Sprintf("export-%x", sha256.Sum256(key))
			result := findingintake.PublishedExport{ExportID: id, SnapshotAt: snapshot.SnapshotAt,
				Snapshot:    write("finding-export-snapshot."+id, "application/json", old),
				Artifact:    write("finding-export."+id, "application/json", rendered),
				Diagnostics: write("finding-export-diagnostics."+id, "application/json", diagnosticData)}
			blocked(path, "incomplete export")
			proof, err := json.Marshal(map[string]any{"schema": "contractor.findings.export-publication.v1", "request_digest": snapshot.RequestDigest, "published": result})
			must(err)
			write("finding-export-receipt."+id, "application/json", proof)
			if backend == "filesystem" {
				blocked("", "missing filesystem")
			}
			exec(`UPDATE audit_artifact_links SET artifact_digest='sha256:'||repeat('0',64) WHERE logical_key='report/summary'`)
			blocked(path, "wrong linked digest")
			exec(`UPDATE audit_artifact_links SET artifact_digest=$1 WHERE logical_key='report/summary'`, summary.Digest)
			exec(`UPDATE audit_artifact_links SET source_provenance=jsonb_set(source_provenance,'{source,scope_id}','"foreign"') WHERE logical_key='assertion-source'`)
			blocked(path, "wrong assertion owner")
			exec(`UPDATE audit_artifact_links SET source_provenance=jsonb_build_object('source',$1::jsonb) WHERE logical_key='assertion-source'`, source)
			must(migrate(path))
			must(migrate(path))
			var intact bool
			must(pool.QueryRow(ctx, `SELECT (SELECT count(*)=6 AND bool_and(artifact_scope='audit') FROM audit_artifact_links)
 AND (SELECT count(*)=6 FROM artifact_bindings WHERE scope_kind='audit' AND scope_id='audit')
 AND (SELECT count(*)=1 AND bool_and(namespace='evidence') FROM artifact_binding_revisions WHERE scope_kind='project')
 AND (SELECT count(*)=1 AND bool_and(namespace='evidence') FROM artifact_bindings WHERE scope_kind='project')
 AND NOT EXISTS(SELECT FROM artifact_blobs WHERE sha256=sha256($1::bytea))`, proof).Scan(&intact))
			if !intact {
				t.Fatal("conversion changed owner, evidence or retained proof")
			}
			read, _ := artifacts.NewService(repository).Scoped(audit)
			for k, exact := range map[string]contracts.ExactArtifact{"report/machine": machine, "report/summary": summary, "assertion-source": source.Exact()} {
				stored, err := querystore.New(pool, storage).GetArtifactLink(ctx, "audit", k)
				must(err)
				must(exact.Verify(stored.Artifact))
				_, err = read.ReadExact(ctx, stored.Artifact)
				must(err)
			}
			// Only the owner's authorization query can run on replay. The remaining
			// service dependencies needed to read mutable Findings are deliberately absent.
			publisher, err := findingintake.NewCollectionPublisher(pool, &auditservice.Service{}, storage)
			must(err)
			replay, err := publisher.PublishFindingExport(ctx, "owner", "audit", request)
			must(err)
			if !replay.Replayed || replay.ExportID != id || replay.SnapshotAt != result.SnapshotAt || replay.Artifact.Verify(result.Artifact) != nil || replay.Snapshot.Verify(result.Snapshot) != nil || replay.Diagnostics.Verify(result.Diagnostics) != nil {
				t.Fatalf("replayed a different group: %+v", replay)
			}
			download, err := publisher.ReadFindingExport(ctx, "owner", "audit", id, "export")
			must(err)
			if !bytes.Equal(download.Read.Payload.Data, rendered) {
				t.Fatal("regenerated migrated export")
			}
			_, err = publisher.ReadFindingExport(ctx, "foreign", "audit", id, "export")
			if err == nil {
				t.Fatal("cross-owner export")
			}
			// Exercise the real drained deletion and the independently retained
			// Project pin, even when both owners shared one immutable version.
			store := auditstoretest.NewStore(pool, storage).WithPurgeDependencies(findingintake.DeleteAuditHoldsBatch)
			_, _, err = store.RequestDelete(ctx, auditstore.DeleteParams{OwnerID: "owner", AuditID: "audit", ExpectedRevision: 3, IdempotencyKey: "delete", RequestDigest: contentdigest.Bytes([]byte("delete"))})
			must(err)
			claims, err := store.Claim(ctx, auditstore.ClaimParams{HolderID: "purge", Lease: time.Minute, Limit: 1})
			must(err)
			if len(claims) != 1 {
				t.Fatalf("missing purge claim: %+v", claims)
			}
			for range 2 {
				must(store.PurgeClaimed(ctx, claims[0]))
			}
			var empty bool
			must(pool.QueryRow(ctx, `SELECT NOT EXISTS(SELECT FROM audits)
            AND NOT EXISTS(SELECT FROM audit_artifact_links)
            AND NOT EXISTS(SELECT FROM artifact_binding_revisions WHERE scope_kind='audit')`).Scan(&empty))
			if !empty {
				t.Fatal("migrated private group survived owner purge")
			}

			independent, _ := artifacts.NewService(repository).Scoped(project)
			_, err = independent.ReadExact(ctx, contracts.ExactContent(shared.Ref, machine.MediaType, machineData))
			must(err)
			if _, err = repository.CreateFrozen(ctx, project, contracts.ArtifactRef{Namespace: namespace, Name: "obsolete"}, artifacts.Payload{MediaType: machine.MediaType, Data: machineData}); err == nil || !strings.Contains(err.Error(), "project_no_private_audit_documents") {
				t.Fatalf("reserved binding accepted: %v", err)
			}
		})
	}
}
