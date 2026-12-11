//go:build integration

package auditcontroller

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditservice"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func TestPostgresProposalBudgetSnapshotDoesNotReserveAdmission(t *testing.T) {
	h := newCommonControllerHarness(t, func(p *auditcontract.Program) {
		p.Workflows["generate"] = generationBinding()
		p.InitialWork = []auditcontract.InitialWork{{Key: "generate", Workflow: "generate", Objective: "Generate a bounded proposal"}}
		p.Limits.MaxTasks, p.Limits.MaxTasksPerIteration = 3, 2
		p.Limits.MaxSubmittedRuns = 4
		p.Limits.MaxHypotheses, p.Limits.MaxHypothesisRevisions = 1, 1
		p.Limits.MaxHypothesisBytes = 1 << 20
	})
	ctx := t.Context()
	c := h.commonController(t)
	step := func() {
		t.Helper()
		if changed, err := c.RunOnce(ctx); err != nil || !changed {
			t.Fatal(changed, err)
		}
	}
	step()
	step()
	rows, err := h.audits.ListExecutions(ctx, h.started.Audit.AuditID)
	if err != nil || len(rows) != 1 || rows[0].RunID == nil {
		t.Fatal(rows, err)
	}
	producer := rows[0]
	run, _ := h.artifacts.Run(*producer.RunID)
	context, err := run.Read(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "analysis"})
	if err != nil {
		t.Fatal(err)
	}
	var selected auditcontract.ProposalContext
	if err = json.Unmarshal(context.Payload.Data, &selected); err != nil {
		t.Fatal(err)
	}
	// Iteration capacity is smaller than the global Task remainder (2). The
	// producer already consumes one Task and one reserved attempt.
	want := auditcontract.ProposalBudget{Tasks: 1, Hypotheses: 1, HypothesisRevisions: 1, HypothesisBytes: 1 << 20, SubmittedRuns: 3}
	if selected.RemainingBudget != want {
		t.Fatalf("remaining=%+v want=%+v", selected.RemainingBudget, want)
	}
	current, err := h.service.Get(ctx, "owner", h.started.Audit.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = h.service.WriteHypothesis(ctx, auditservice.HypothesisMutationParams{
		MutationParams: auditservice.MutationParams{OwnerID: "owner", AuditID: current.AuditID, ExpectedRevision: current.Revision, IdempotencyKey: "concurrent-hypothesis", RequestDigest: contentdigest.Bytes([]byte("concurrent-hypothesis"))},
		Content:        auditservice.HypothesisContent{Key: "manual", Statement: "A different actor can cross this boundary", Scope: map[string]string{}, Grounds: "An independent owner observation"},
	})
	if err != nil {
		t.Fatal(err)
	}
	data := []byte(`{"schema":"contractor.audit.proposals.v1","hypotheses":{"new":{"statement":"The selected actor can cross a boundary","scope":{},"grounds":"Exact selected source"}},"work":[]}`)
	if _, err := auditcontract.Decode(data, context.Payload.Data); err != nil {
		t.Fatalf("proposal fits the frozen snapshot: %v", err)
	}
	finishGenerationTestOutput(t, h, *producer.RunID, "proposals", data)
	step()
	step()
	hypotheses, err := h.service.Hypotheses(ctx, auditstore.ListHypothesesParams{OwnerID: "owner", AuditID: current.AuditID, Limit: 10})
	if err != nil || len(hypotheses.Items) != 1 || hypotheses.Items[0].SourceKey != "manual" {
		t.Fatal("stale snapshot bypassed atomic hypothesis capacity", hypotheses, err)
	}
	tasks, err := h.service.Tasks(ctx, auditstore.ListTasksParams{OwnerID: "owner", AuditID: current.AuditID, Limit: 10})
	if err != nil || len(tasks.Tasks) != 1 || tasks.Tasks[0].GapCode == nil || *tasks.Tasks[0].GapCode != "prepared-work-invalid" {
		t.Fatal("stale package must settle as an explicit gap without partial membership", tasks, err)
	}
}
