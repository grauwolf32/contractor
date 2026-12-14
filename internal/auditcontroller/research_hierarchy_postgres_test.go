//go:build integration

package auditcontroller

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditservice"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func TestPostgresResearchParentSurvivesEdits(t *testing.T) {
	h := newCommonControllerHarness(t, func(p *auditcontract.Program) {
		p.Workflows["explore"] = generationBinding()
		p.InitialWork = []auditcontract.InitialWork{{Key: "explore", Workflow: "explore", Objective: "Derive an order rule"}}
		p.Limits.MaxHypotheses, p.Limits.MaxHypothesisRevisions = 4, 8
		p.Limits.MaxHypothesisBytes = 1 << 20
	})
	ctx := t.Context()
	id := h.started.Audit.AuditID
	controller := h.commonController(t)
	advance := func() {
		t.Helper()
		if changed, err := controller.RunOnce(ctx); err != nil || !changed {
			t.Fatal(changed, err)
		}
	}
	advance()
	advance()
	executions, err := h.audits.ListExecutions(ctx, id)
	if err != nil || len(executions) != 1 || executions[0].RunID == nil {
		t.Fatal(executions, err)
	}
	payload, err := json.Marshal(auditcontract.Proposals{
		Schema: auditcontract.ProposalsSchema,
		Hypotheses: map[string]auditcontract.ProposedHypothesis{
			"child": {Statement: "Inclusive threshold", Scope: map[string]string{}, Grounds: "Test at 100", Parent: "root"},
			"root":  {Statement: "Amount rule", Scope: map[string]string{}, Grounds: "Different amounts"},
		}, Work: []auditcontract.InitialWork{},
	})
	if err != nil {
		t.Fatal(err)
	}
	finishGenerationTestOutput(t, h, *executions[0].RunID, "proposals", payload)
	advance()
	advance()
	page, err := h.service.Hypotheses(ctx, auditstore.ListHypothesesParams{OwnerID: "owner", AuditID: id, Limit: 10})
	if err != nil || len(page.Items) != 2 {
		t.Fatal(page, err)
	}
	child, root := page.Items[0], page.Items[1]
	if child.Document.Parent == nil {
		child, root = root, child
	}
	want := auditcontract.HypothesisRef{ID: root.Document.ID, Revision: 1}
	if child.Document.Parent == nil || *child.Document.Parent != want {
		t.Fatal("unresolved parent", child)
	}
	for _, item := range []auditstore.Hypothesis{root, child} {
		audit, err := h.service.Get(ctx, "owner", id)
		if err != nil {
			t.Fatal(err)
		}
		key := "edit-" + item.SourceKey
		edit := auditservice.HypothesisMutationParams{
			MutationParams: auditservice.MutationParams{OwnerID: "owner", AuditID: id, ExpectedRevision: audit.Revision, IdempotencyKey: key, RequestDigest: contentdigest.Bytes([]byte(key))},
			HypothesisID:   item.Document.ID,
			Content:        auditservice.HypothesisContent{Key: item.SourceKey, Statement: item.Document.Statement + " (revised)", Scope: item.Document.Scope, Grounds: item.Document.Grounds},
		}
		for _, wantReplay := range []bool{false, true} {
			accepted, replayed, err := h.service.WriteHypothesis(ctx, edit)
			if err != nil || replayed != wantReplay || len(accepted.Hypotheses) != 1 || accepted.Hypotheses[0].Revision != 2 {
				t.Fatal(accepted, replayed, err)
			}
		}
	}
	for _, rev := range []uint64{1, 2} {
		saved, err := h.service.Hypothesis(ctx, "owner", id, child.Document.ID, rev)
		if err != nil || saved.Document.Parent == nil || *saved.Document.Parent != want || saved.Ordinal != child.Ordinal {
			t.Fatal("unstable parent or ordinal", saved, err)
		}
	}
}
