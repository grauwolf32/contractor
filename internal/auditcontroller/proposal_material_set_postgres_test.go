//go:build integration

package auditcontroller

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
)

func TestPostgresProposalSelectsIndividualMemberForMaterialSet(t *testing.T) {
	for _, scenario := range []string{"context-member", "own-run-member", "wrong-member-media"} {
		t.Run(scenario, func(t *testing.T) {
			h := newCommonControllerHarness(t, func(p *auditcontract.Program) {
				generator := generationBinding()
				generator.Inputs["material"] = auditcontract.InputMapping{Source: "audit-input", Name: "openapi"}
				p.Workflows["generate"] = generator
				p.Workflows["check"] = auditcontract.ProgramWorkflow{
					Ref:        "audit-selected-set-check@1",
					Inputs:     map[string]auditcontract.InputMapping{"source": {Source: "audit-input", Name: "source"}, "context": {Source: "task-context"}, "documents": {Source: "task-input"}},
					Parameters: map[string]string{}, Outputs: map[string]string{"result": "result"},
				}
				p.InitialWork = []auditcontract.InitialWork{{Key: "generate", Workflow: "generate", Objective: "Select ordinary exact members"}}
				p.Limits.MaxHypotheses, p.Limits.MaxHypothesisRevisions = 4, 4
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
			executions, err := h.audits.ListExecutions(ctx, h.started.Audit.AuditID)
			if err != nil || len(executions) != 1 || executions[0].RunID == nil {
				t.Fatal(executions, err)
			}
			producer := executions[0]
			run, _ := h.artifacts.Run(*producer.RunID)
			context, err := run.Read(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "analysis"})
			if err != nil {
				t.Fatal(err)
			}
			var selected auditcontract.ProposalContext
			if err = json.Unmarshal(context.Payload.Data, &selected); err != nil {
				t.Fatal(err)
			}
			var handle string
			var original auditcontract.Material
			for key, material := range selected.Materials {
				handle, original = key, selected.InputSources[key]
				if material.MediaType != "application/json" {
					t.Fatal("fixture requires a JSON singleton")
				}
			}
			proposal := auditcontract.Proposals{Schema: auditcontract.ProposalsSchema, Hypotheses: map[string]auditcontract.ProposedHypothesis{"candidate": {Statement: "The selected source supports a scoped assertion", Scope: map[string]string{}, Grounds: "Exact selected material"}}}
			if scenario != "context-member" {
				media, data := "application/json", []byte(`{"schema":"ordinary-result","value":1}`)
				if scenario == "wrong-member-media" {
					media, data = "text/plain", []byte("not a JSON member")
				}
				written, err := run.Write(ctx, contracts.ArtifactRef{Namespace: "generator", Name: "selection"}, artifacts.Payload{MediaType: media, Data: data}, nil)
				if err != nil {
					t.Fatal(err)
				}
				metadata, err := run.Metadata(ctx, written.Ref)
				if err != nil {
					t.Fatal(err)
				}
				original = auditcontract.Material{ScopeKind: "run", ScopeID: *producer.RunID, Ref: metadata.Ref, Digest: metadata.Digest, MediaType: metadata.MediaType, SizeBytes: metadata.Size}
				handle = "choice"
				proposal.SelectedMaterials = map[string]contracts.ArtifactRef{handle: written.Ref}
			}
			proposal.Work = []auditcontract.InitialWork{
				{Key: "first", Workflow: "check", Objective: "Check the first condition", Hypothesis: "candidate", Inputs: map[string]string{"documents": handle}},
				{Key: "second", Workflow: "check", Objective: "Check a distinct condition against the same exact member", Hypothesis: "candidate", Inputs: map[string]string{"documents": handle}},
			}
			data, _ := json.Marshal(proposal)
			finishGenerationTestOutput(t, h, *producer.RunID, "proposals", data)
			step()
			step()
			tasks, err := h.service.Tasks(ctx, auditstore.ListTasksParams{OwnerID: "owner", AuditID: h.started.Audit.AuditID, Limit: 10})
			if err != nil {
				t.Fatal(err)
			}
			if scenario == "wrong-member-media" {
				if len(tasks.Tasks) != 1 || tasks.Tasks[0].GapCode == nil || *tasks.Tasks[0].GapCode != "prepared-work-invalid" {
					t.Fatal("incompatible member must reject the entire batch", tasks)
				}
				return
			}
			if len(tasks.Tasks) != 3 {
				t.Fatalf("expected two accepted checks, got %+v", tasks)
			}
			// Intake replay under another controller tick cannot duplicate Tasks.
			step()
			executions, err = h.audits.ListExecutions(ctx, h.started.Audit.AuditID)
			if err != nil || len(executions) != 2 || executions[1].RunID == nil {
				t.Fatal(executions, err)
			}
			checker, _ := h.artifacts.Run(*executions[1].RunID)
			setValue, err := checker.Read(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "documents"})
			if err != nil {
				t.Fatal(err)
			}
			set, err := contracts.DecodeMaterialSet(setValue.Payload.Data)
			if err != nil || len(set.Materials) != 1 || set.Materials[0].Digest != original.Digest || set.Materials[0].SizeBytes != original.SizeBytes {
				t.Fatal("selected member identity changed", set, err)
			}
			read, err := checker.Read(ctx, set.Materials[0].Ref)
			if err != nil || read.Payload.MediaType != original.MediaType {
				t.Fatal("member is not readable in checking Run", err)
			}
			if !tasks.Tasks[1].Document.Inputs["documents"].Ref.SameExact(tasks.Tasks[2].Document.Inputs["documents"].Ref) {
				t.Fatal("same selected member created different native sets")
			}
		})
	}
}
