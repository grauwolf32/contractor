package evalservice

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalstore"
)

func TestSharedPostgresEvalPrivateAuditReport(t *testing.T) {
	ctx := t.Context()
	h, e, member, claim, _ := evalAuditExecution(t)
	storage := artifactpgtest.NewStorage()
	store := evalstore.NewPostgresStore(h.pool, storage)
	service := artifacts.NewService(storage.Repository(h.pool))
	scope, err := artifacts.AuditScope(claim.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	link := func(key, name, media, body string) evaldomain.Artifact {
		t.Helper()
		target := artifacts.ArtifactRef{Namespace: auditdomain.ArtifactNamespace(claim.AuditID), Name: name}
		payload := artifacts.Payload{MediaType: media, Data: []byte(body)}
		w, err := service.CreateFrozen(ctx, scope, target, payload)
		if err != nil {
			t.Fatal(err)
		}
		raw, err := json.Marshal(w.Ref)
		if err != nil {
			t.Fatal(err)
		}
		digest := evaldomain.Digest(payload.Data)
		if _, err = h.pool.Exec(ctx, `INSERT INTO audit_artifact_links
(audit_id,logical_key,artifact_scope,artifact_ref,artifact_digest,media_type,size_bytes,source_provenance)
VALUES ($1,$2,'audit',$3,$4,$5,$6,'{}')`, claim.AuditID, key, raw, digest, media, w.Size); err != nil {
			t.Fatal(err)
		}
		return evaldomain.Artifact{Scope: "audit", ScopeID: claim.AuditID, Namespace: target.Namespace, Name: name, Revision: *w.Ref.Revision, SHA256: digest, MediaType: media, SizeBytes: w.Size}
	}
	machine := link(auditstore.ReportMachineLogicalKey, "report.json", "application/json", `{"coverage":[],"findings":[]}`)
	summary := link(auditstore.ReportSummaryLogicalKey, "report.md", "text/markdown", "# Check")
	private := link("private/notes", "notes.json", "application/json", "{}")
	execution := evaldomain.ExecutionRef{Kind: "audit", ID: claim.AuditID}
	for slot, want := range map[string]evaldomain.Artifact{"report": machine, "coverage": machine, "findings": machine, "summary": summary} {
		got, err := resolveOutput(ctx, store, e.OwnerID, execution, slot)
		if err != nil || got != want {
			t.Fatalf("resolve %s: %+v, %v", slot, got, err)
		}
		if err = store.AuthorizeEvidence(ctx, e.OwnerID, e.ID, member, got); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := resolveOutput(ctx, store, "other", execution, "report"); !evaldomain.IsCode(err, "eval_not_found") {
		t.Fatalf("other owner: %v", err)
	}
	project, other, wrong := machine, machine, machine
	if err = h.pool.QueryRow(ctx, `SELECT project_id FROM audits WHERE audit_id=$1`, claim.AuditID).Scan(&project.ScopeID); err != nil {
		t.Fatal(err)
	}
	project.Scope, other.ScopeID, wrong.Revision = "project", "other-audit", "wrong"
	for _, ref := range []evaldomain.Artifact{project, other, wrong, private} {
		if err = store.AuthorizeEvidence(ctx, e.OwnerID, e.ID, member, ref); !evaldomain.IsCode(err, "eval_not_found") {
			t.Fatalf("accepted unrelated reference %+v: %v", ref, err)
		}
	}
	result := evaldomain.ResultInput{Outputs: map[string]evaldomain.Artifact{"report": machine}, Evidence: []evaldomain.Evidence{{ID: "report", Artifact: machine}}}
	check := evaldomain.Check{ID: "shape", Evaluator: "json-schema@1", Required: true, ImplementationSHA256: NativePolicySHA256(), Parameters: map[string]string{"output": "report", "schema": "json@1"}}
	checks, err := runNativeChecks(ctx, h.pool, []evaldomain.Check{check}, nil, result, storage)
	if err != nil || len(checks) != 1 || checks[0].Status != "pass" {
		t.Fatalf("exact check: %+v, %v", checks, err)
	}

	// Exercise the real revision purge and invalidation trigger, rolling back
	// this isolated step so the fixture never commits a half-purged Audit.
	tx, err := h.pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if _, err = tx.Exec(ctx, `INSERT INTO eval_evidence_refs
(experiment_id,member_id,record_sha256,scope_kind,scope_id,namespace,name,revision)
VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`, e.ID, member, evaldomain.Digest([]byte("retained")), machine.Scope, machine.ScopeID, machine.Namespace, machine.Name, machine.Revision); err != nil {
		t.Fatal(err)
	}
	revision := func() int64 {
		t.Helper()
		var n int64
		if err := tx.QueryRow(ctx, `SELECT revision FROM eval_member_projections WHERE experiment_id=$1 AND member_id=$2`, e.ID, member).Scan(&n); err != nil {
			t.Fatal(err)
		}
		return n
	}
	before := revision()
	purge, err := storage.Purger(tx)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = purge.PurgeAudit(ctx, claim.AuditID); err != nil {
		t.Fatal(err)
	}
	if revision() <= before {
		t.Fatal("deleting evidence did not invalidate the member projection")
	}
	if err = evalstore.NewTxStore(tx, storage).VerifyEvidence(ctx, machine); !evaldomain.IsCode(err, "eval_evidence_unavailable") {
		t.Fatalf("after purge: %v", err)
	}
}
