package auditservice

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/findingintake"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
)

type factPublisher func(id string, refs ...contracts.ArtifactRef) (findingintake.Receipt, error)

func observationFixture(t *testing.T) (judgmentFixture, factPublisher) {
	t.Helper()
	ctx := t.Context()
	f := newJudgmentSelectionFixture(t, 1, 1, true, contracts.ToolsetSelection{Ref: contracts.ToolsetRef{ToolsetID: "security-findings", Version: "1"}, Tools: []string{"fact"}})
	storage := artifactpgtest.NewStorage()
	grant := f.grant
	grant.RuntimeAgentID, grant.RuntimeInstanceID = strings.Repeat("a", 64), "document-instance"
	workflow := f.pinned.Workflows["inspect"]
	binding := workflow.Stages[workflow.EntryStage].Agents[grant.LogicalAgentName]
	runs := runstore.NewPostgresStore(f.pool, storage)
	parent, err := runs.GetRun(ctx, grant.RunID)
	if err != nil || parent.AuditCompletion == nil {
		t.Fatalf("missing pinned check: %v", err)
	}
	if err := runs.RecordStageAllocation(ctx, runstore.StageAllocation{
		CompletionContract: &parent.AuditCompletion.Contract,
		AllocationID:       grant.AllocationID, StageExecutionID: grant.StageExecutionID,
		LogicalAgentName: grant.LogicalAgentName, Namespace: grant.Namespace, AgentTemplateRef: binding.Template.Ref, WorkerRuntimeRef: binding.Template.Runtime,
		RuntimeAgentID: grant.RuntimeAgentID, RuntimeAgentInstanceID: grant.RuntimeInstanceID, RuntimeAgentLabelRevision: 1,
		RuntimeConfigurationSchemaVersion: runstore.AllocationRuntimeConfigurationSchemaVersion, RuntimeConfiguration: runstoretest.WorkerRuntimeConfiguration(),
		PerformanceCollectionPolicy: reporting.PerformanceCollectionDisabled,
	}); err != nil {
		t.Fatal(err)
	}
	f.grant = grant
	key := auditcontract.ExecutionItemKey(0)
	intake, err := findingintake.New(f.pool, storage)
	if err != nil {
		t.Fatal(err)
	}
	publish := func(id string, refs ...contracts.ArtifactRef) (findingintake.Receipt, error) {
		ids := make([]string, len(refs))
		for i := range refs {
			ids[i] = fmt.Sprintf("evidence-%d", i+1)
		}
		submissionID := fmt.Sprintf("finding-%x", sha256.Sum256([]byte("contractor.finding.submission.v1\x00document-read\x00"+id)))
		proposal := auditdomain.FindingProposal{Schema: auditdomain.FindingProposalSchema, ClientKey: id, Title: "Edition " + id, Description: "The document is marked edition one", SeveritySuggestion: "informational",
			Subject: &auditdomain.FindingSubject{Kind: "code", Key: "document"}, Preconditions: []string{}, StandardRefs: []auditdomain.StandardReference{}, EvidenceIDs: ids, ProposedChecks: []auditdomain.ProposedCheck{}, Limitations: []string{}}
		got, replayed, err := intake.Submit(ctx, grant, findingintake.Submission{APIVersion: contracts.APIVersion, InvocationID: "document-read", SubmissionID: submissionID, ItemKey: &key, Proposal: proposal, EvidenceRefs: refs})
		if replayed {
			t.Fatal("unexpected replay")
		}
		return got, err
	}
	return f, publish
}

func TestSharedPostgresEvidenceAndFactRetainOneObservation(t *testing.T) {
	ctx := t.Context()
	f, publish := observationFixture(t)
	grant := f.grant
	storage := artifactpgtest.NewStorage()
	service := artifacts.NewService(storage.Repository(f.pool))
	run, _ := service.Run(grant.RunID)
	target := contracts.ArtifactRef{Namespace: grant.Namespace, Name: "document"}
	payload := artifacts.Payload{MediaType: "text/plain", Data: []byte("edition one")}
	original, err := run.Write(ctx, target, payload, nil)
	if err != nil {
		t.Fatal(err)
	}
	key := auditcontract.ExecutionItemKey(0)
	input := auditcontract.EvidenceSubmission{APIVersion: contracts.APIVersion, InvocationID: "document-read", SubmissionID: "first", ItemKey: key, Sources: []contracts.ArtifactRef{original.Ref}, Interpretation: "The document indicates edition one", TestedConditions: []string{}, Limitations: []string{}}
	evidence, err := f.service.RecordEvidence(ctx, grant, input)
	if err != nil {
		t.Fatal(err)
	}
	alias := evidence.SelectedSources[0].Ref
	again := input
	again.SubmissionID = "again"
	again.Interpretation = "The selected edition matches the index"
	again.Sources = []contracts.ArtifactRef{alias}
	second, err := f.service.RecordEvidence(ctx, grant, again)
	if err != nil || second.Replayed || second.Material.Ref.SameExact(evidence.Material.Ref) || !second.Sources[0].Ref.SameExact(evidence.Sources[0].Ref) {
		t.Fatalf("independent interpretation failed: %v", err)
	}
	duplicate := again
	duplicate.SubmissionID = "duplicate"
	duplicate.Sources = []contracts.ArtifactRef{original.Ref, alias}
	if _, err = f.service.RecordEvidence(ctx, grant, duplicate); !errors.Is(err, ErrInvalid) {
		t.Fatalf("duplicate evidence: %v", err)
	}
	// Equal bytes deliberately exercise independent selection and grouping.
	equal, err := run.Write(ctx, target, payload, original.Ref.Revision)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = publish("via-alias", original.Ref, alias); !errors.Is(err, findingintake.ErrInvalid) {
		t.Fatalf("duplicate fact: %v", err)
	}
	var first findingintake.Receipt
	for i, ref := range []contracts.ArtifactRef{alias, original.Ref, second.SelectedSources[0].Ref, equal.Ref} {
		got, err := publish([]string{"via-alias", "direct", "alias-again", "equal"}[i], ref)
		if err != nil || got.FindingID == nil || len(got.ProjectEvidence) != 1 || !got.Evidence[0].Ref.SameExact(ref) {
			t.Fatalf("publish %d: %v", i, err)
		}
		if i == 0 {
			first = got
			continue
		}
		if first.ReceiptID == got.ReceiptID || *first.FindingID != *got.FindingID || first.ProjectEvidence[0].Ref.SameExact(got.ProjectEvidence[0].Ref) != (i != 3) {
			t.Fatalf("wrong identity for observation %d", i)
		}
	}
	material := first.ProjectEvidence[0]
	if material.Ref.Name != evidence.Sources[0].Ref.Name || material.Ref.Namespace == evidence.Sources[0].Ref.Namespace {
		t.Fatal("incorrect owner binding")
	}
	var total, versions int
	err = f.pool.QueryRow(ctx, `SELECT count(*), count(DISTINCT version_id) FROM artifact_binding_revisions
 WHERE name=$1 AND ((scope_kind='audit' AND scope_id=$2) OR (scope_kind='project' AND scope_id=$3))`, material.Ref.Name, f.audit.AuditID, f.audit.ProjectID).Scan(&total, &versions)
	if err != nil || total != 2 || versions != 1 {
		t.Fatalf("bindings=%d versions=%d: %v", total, versions, err)
	}
}
