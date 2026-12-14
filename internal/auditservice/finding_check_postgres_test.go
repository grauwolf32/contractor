package auditservice

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/grauwolf32/contractor/internal/findingintake"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/rundeletion"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
)

func TestSharedPostgresFindingCheckEvidenceJudgmentAndPurge(t *testing.T) {
	for _, method := range []string{"http", "source"} {
		t.Run(method, func(t *testing.T) { testSharedFindingCheck(t, method == "source") })
	}
}

func testSharedFindingCheck(t *testing.T, source bool) {
	f := newJudgmentFixture(t, 1, true)
	f.service.findings, _ = findingintake.New(f.pool, artifactpgtest.NewStorage())
	ctx := t.Context()
	storage := artifactpgtest.NewStorage()
	runs := runstore.NewPostgresStore(f.pool, storage)
	findingID := seedAuditFinding(t, ctx, f.pool, f.audit.ProjectID, "owner", f.audit.AuditID, "check-source")
	finding, err := f.service.GetProjectFinding(ctx, "owner", f.audit.ProjectID, findingID)
	if err != nil {
		t.Fatal(err)
	}
	selection := contracts.FindingCheck{FindingID: findingID, ReceiptID: "receipt-check-source", Revision: finding.Revision, Assertion: "Reader can read another account's document on the selected target"}
	art := artifacts.NewService(storage.Repository(f.pool))
	if source {
		scope, _ := artifacts.ProjectScope(f.audit.ProjectID)
		archive, err := art.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: "sources", Name: "current"}, artifacts.Payload{MediaType: "application/zip", Data: []byte("current normalized archive")})
		if err != nil {
			t.Fatal(err)
		}
		selection.Source = &archive.Ref
	}
	workflow := f.pinned.Workflows["inspect"]
	raw, err := resolved.EncodeResolvedWorkflowSnapshot(workflow)
	if err != nil {
		t.Fatal(err)
	}
	const runID = "ordinary-finding-check"
	run, err := runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{RunID: runID, OwnerID: "owner", ProjectID: &f.audit.ProjectID, WorkflowName: workflow.Ref.Name, WorkflowVersion: workflow.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: raw, Parameters: map[string]string{}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot(), LaneClass: resolved.EntryLaneClass(workflow)})
	if err != nil {
		t.Fatal(err)
	}
	local, _ := art.Run(runID)
	checkDigest, _ := contentdigest.CanonicalJSON(json.RawMessage(raw))
	contextData, _ := json.Marshal(map[string]any{"schema": "contractor.audit.context.v1", "project_id": f.audit.ProjectID, "finding": selection, "run_id": runID, "workflow_ref": workflow.Ref.Name + "@" + workflow.Ref.Version, "workflow_digest": checkDigest, "items": []any{map[string]any{"item_key": auditcontract.ExecutionItemKey(0), "finding_id": findingID, "objective": selection.Assertion, "evidence": []any{}}}})
	scope, _ := artifacts.RunScope(runID)
	input, err := art.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: "inputs", Name: "context"}, artifacts.Payload{MediaType: "application/json", Data: contextData})
	if err != nil {
		t.Fatal(err)
	}
	spec := workflow.Stages[workflow.EntryStage]
	agent := spec.Agents["builder"]
	pin := runstore.AuditCompletionSnapshot{Finding: &selection, Stage: workflow.EntryStage, Agent: "builder", Contract: contracts.WorkerCompletionContract{Kind: contracts.AuditCheckResultsV1, Context: input.Ref, ResultArtifact: contracts.ArtifactRef{Namespace: agent.Namespace, Name: "report"}}}
	foreign := selection
	foreign.ReceiptID = "another-source"
	badPin := pin
	badPin.Finding = &foreign
	if err = runs.SetAuditCompletion(ctx, runID, badPin); !errors.Is(err, runstore.ErrInvalid) {
		t.Fatalf("pin/context mismatch admitted: %v", err)
	}
	if err = runs.SetAuditCompletion(ctx, runID, pin); err != nil {
		t.Fatal(err)
	}
	for _, states := range [][2]runstore.WorkflowRunState{{runstore.RunInitializing, runstore.RunPending}, {runstore.RunPending, runstore.RunRunning}} {
		if _, err = runs.TransitionRun(ctx, runID, states[0], states[1], runstore.Reason{Code: "fixture"}); err != nil {
			t.Fatal(err)
		}
	}
	stageRaw, _ := json.Marshal(spec)
	stage, err := runs.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{LaneClass: resolved.LaneClassModel, StageExecutionID: "ordinary-check-stage", RunID: runID, StageName: workflow.EntryStage, Attempt: 1, StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageRaw, StageContextSchemaVersion: contracts.APIVersion, StageContext: runstore.StageContextSnapshot{}})
	if err != nil {
		t.Fatal(err)
	}
	grant := controlplane.AllocationGrant{AllocationID: "ordinary-check-allocation", RunID: runID, StageExecutionID: stage.StageExecutionID, LogicalAgentName: "builder", Namespace: agent.Namespace, ReadPolicy: controlplane.ReadCurrentRun, WritePolicy: controlplane.WriteInputsAndIntermediates}
	payload := artifacts.Payload{MediaType: "text/plain", Data: []byte("Actual controlled response for reader A includes document B")}
	if source {
		payload = artifacts.Payload{MediaType: "application/zip", Data: []byte("current normalized archive")}
	}
	observation, err := local.Write(ctx, contracts.ArtifactRef{Namespace: agent.Namespace, Name: "observation"}, payload, nil)
	if err != nil {
		t.Fatal(err)
	}
	historicalSource := observation.Ref
	if source {
		project, _ := artifacts.ProjectScope(f.audit.ProjectID)
		fork, err := art.Fork(ctx, artifacts.Fork{Source: project, SourceRef: *selection.Source, Target: scope, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: "source"}, Kind: artifacts.LineageInputFork, Frozen: true})
		if err != nil {
			t.Fatal(err)
		}
		observation.Ref = fork.TargetRef
	}
	evidenceInput := auditcontract.EvidenceSubmission{APIVersion: contracts.APIVersion, InvocationID: "invocation", SubmissionID: "observation", ItemKey: auditcontract.ExecutionItemKey(0), Sources: []contracts.ArtifactRef{observation.Ref}, Interpretation: "Observed the selected object access", TestedConditions: []string{"reader A, fixture deployment"}, Limitations: []string{}}
	if source {
		// Identical bytes under another revision are not the selected exact archive.
		historical := evidenceInput
		historical.SubmissionID, historical.Sources = "historical", []contracts.ArtifactRef{historicalSource}
		accepted, err := f.service.RecordEvidence(ctx, grant, historical)
		if err != nil {
			t.Fatal(err)
		}
		for _, verdict := range []string{"supported", "refuted"} {
			update := judgmentInput(evidenceInput.ItemKey, "Historical evidence cannot establish the current source conclusion", "historical-"+verdict, 0)
			update.Items[0].Conclusion.Verdict = &verdict
			update.Items[0].Conclusion.Evidence = []auditcontract.Material{accepted.Material}
			if _, err := f.service.RecordJudgments(ctx, grant, update); !errors.Is(err, ErrInvalid) {
				t.Fatalf("%s admitted without current source evidence: %v", verdict, err)
			}
		}
	}
	evidence, err := f.service.RecordEvidence(ctx, grant, evidenceInput)
	if err != nil {
		t.Fatal(err)
	}
	if evidence.Material.ScopeKind != "project" || evidence.Material.ScopeID != f.audit.ProjectID || len(evidence.Sources) != 1 {
		t.Fatalf("wrong owner: %+v", evidence)
	}
	initialHistory, err := f.service.findings.ListProjectSourceHistory(ctx, "owner", f.audit.ProjectID, selection.ReceiptID, "", 64, nil)
	expectedHistory := 1
	if source {
		expectedHistory++
	}
	if err != nil || len(initialHistory.Items) != expectedHistory {
		t.Fatalf("initial acknowledgement: %+v %v", initialHistory, err)
	}
	// Reuse the existing history-scale fixture. New acceptance must read only
	// this Run's receipts, independently of the source's lifetime fanout.
	prefix := strings.Split(initialHistory.Items[0].ID, "check-")[0]
	if _, err = f.pool.Exec(ctx, projectFindingScaleHistorySQL, f.audit.ProjectID, initialHistory.Items[0].ID, prefix); err != nil {
		t.Fatal(err)
	}
	bad := evidenceInput
	bad.ItemKey = auditcontract.ExecutionItemKey(1)
	bad.SubmissionID = "foreign-member"
	if _, err = f.service.RecordEvidence(ctx, grant, bad); err == nil {
		t.Fatal("unassigned member admitted")
	}
	verdict := "supported"
	judgment := judgmentInput(evidenceInput.ItemKey, "Control and probe support the scoped assertion", "check", 0)
	judgment.Items[0].Conclusion.Verdict = &verdict
	judgment.Items[0].Conclusion.TestedConditions = evidenceInput.TestedConditions
	judgment.Items[0].Conclusion.Evidence = evidence.Sources
	if source {
		// The Runtime selects the admitted evidence record, not only the ZIP itself.
		judgment.Items[0].Conclusion.Evidence = []auditcontract.Material{evidence.Material}
	}
	// Concurrent equal submissions share one effect. Only the transaction
	// that created the immutable result advances the Project revision.
	type reply struct {
		value auditcontract.JudgmentReceipt
		err   error
	}
	attempts := make(chan reply, 2)
	start := make(chan struct{})
	for range 2 {
		go func() {
			<-start
			value, err := f.service.RecordJudgments(ctx, grant, judgment)
			attempts <- reply{value, err}
		}()
	}
	close(start)
	first, second := <-attempts, <-attempts
	if first.err != nil || second.err != nil || first.value.Replayed == second.value.Replayed || !first.value.Material.Ref.SameExact(second.value.Material.Ref) {
		t.Fatalf("concurrent judgment: %v / %v", first, second)
	}
	accepted := first.value
	page, err := f.service.findings.ListProjectSourceHistory(ctx, "owner", f.audit.ProjectID, selection.ReceiptID, "", 1, nil)
	if err != nil || page.ProjectRevision != initialHistory.ProjectRevision+1 {
		t.Fatalf("concurrent retries advanced Project fence: %v %v", page, err)
	}
	if len(accepted.Generations) != 1 || accepted.Generations[0].FindingID != findingID || accepted.Generations[0].TaskID != "" {
		t.Fatalf("invented Task: %+v", accepted)
	}
	sameKey := judgment
	sameKey.Items = append([]auditcontract.JudgmentUpdate{}, judgment.Items...)
	sameKey.Items[0].Conclusion.Rationale = "Changed bytes under an existing receipt"
	if _, err = f.service.RecordJudgments(ctx, grant, sameKey); !errors.Is(err, auditstore.ErrConflict) {
		t.Fatalf("changed receipt bytes: %v", err)
	}
	changed := judgment
	changed.SubmissionID = "changed"
	changed.Items = append([]auditcontract.JudgmentUpdate{}, judgment.Items...)
	changed.Items[0].Conclusion.Rationale = "A different conclusion on stale base"
	if _, err = f.service.RecordJudgments(ctx, grant, changed); !errors.As(err, new(*JudgmentStaleError)) {
		t.Fatalf("stale correction: %v", err)
	}
	changed.Items[0].BaseGeneration = 1
	changed.Items[0].Conclusion.Evidence = evidence.Sources
	corrected, err := f.service.RecordJudgments(ctx, grant, changed)
	if err != nil || corrected.Generations[0].Generation != 2 || corrected.Generations[0].FindingID != findingID {
		t.Fatalf("Finding correction: %+v %v", corrected, err)
	}
	grant.WriteFenced = true
	if replay, err := f.service.RecordEvidence(ctx, grant, evidenceInput); err != nil || !replay.Replayed {
		t.Fatalf("fenced evidence reconciliation: %+v %v", replay, err)
	}
	if replay, err := f.service.RecordJudgments(ctx, grant, judgment); err != nil || !replay.Replayed || !replay.Material.Ref.SameExact(accepted.Material.Ref) {
		t.Fatalf("judgment reconciliation: %+v %v", replay, err)
	}
	changed.SubmissionID = "closed"
	changed.Items[0].BaseGeneration = 1
	if _, err = f.service.RecordJudgments(ctx, grant, changed); !errors.Is(err, auditstore.ErrPrecondition) {
		t.Fatalf("late write: %v", err)
	}
	if _, err = runs.TransitionRun(ctx, runID, runstore.RunRunning, runstore.RunFailed, runstore.Reason{Code: "fixture_failure"}); err != nil {
		t.Fatal(err)
	}
	if err = rundeletion.New(f.pool, storage).DeleteReleasedTerminalRun(ctx, "owner", runID); err != nil {
		t.Fatal(err)
	}
	project, _ := art.Project(f.audit.ProjectID)
	if _, err = project.ReadExact(ctx, accepted.Material.Exact()); err != nil {
		t.Fatalf("accepted result lost on failed Run purge: %v", err)
	}
	if _, err = project.ReadExact(ctx, evidence.Sources[0].Exact()); err != nil {
		t.Fatalf("partial evidence lost on purge: %v", err)
	}
	for _, item := range []auditcontract.JudgmentReceipt{accepted, corrected} {
		saved, producer, err := findinghistory.Baseline(ctx, f.pool, f.audit.ProjectID, selection.ReceiptID, item.Material.Ref)
		if err != nil || producer != runID || saved.Artifact.Verify(item.Material.Exact()) != nil {
			t.Fatalf("lost exact correction generation: %v %v", saved, err)
		}
	}
	if _, _, err := findinghistory.Baseline(ctx, f.pool, f.audit.ProjectID, "foreign-receipt", accepted.Material.Ref); !errors.Is(err, pgx.ErrNoRows) {
		t.Fatalf("foreign baseline: %v", err)
	}
	var serviceFiles int
	if err = f.pool.QueryRow(ctx, `SELECT count(*) FROM artifact_bindings WHERE scope_kind='project' AND scope_id=$1 AND namespace='finding-history'`, f.audit.ProjectID).Scan(&serviceFiles); err != nil || serviceFiles != 0 {
		t.Fatalf("Project history files: %d %v", serviceFiles, err)
	}
	current, err := f.service.GetProjectFinding(ctx, "owner", f.audit.ProjectID, findingID)
	if err != nil || current.State != nil {
		t.Fatalf("assessment changed: %+v %v", current, err)
	}
	history, err := f.service.findings.ListProjectSourceHistory(ctx, "owner", f.audit.ProjectID, selection.ReceiptID, "", 64, nil)
	if err != nil || len(history.Items) != 64 || history.ProjectRevision != page.ProjectRevision+2 {
		t.Fatalf("history: %d %v", len(history.Items), err)
	}
	for _, meta := range history.Items[:3] {
		if !strings.Contains(meta.ID, ".check-") {
			t.Fatal("new acknowledgements missing from the 10000-record history")
		}
	}
	if run.AuditExecutionID != nil || run.PublicationMode != runstore.PublicationOrdinary {
		t.Fatal("ordinary Run acquired Audit identity")
	}
}

// Seed distinct operation provenance facts. These source facts are unrelated to
// the current check Run and must not enter its acceptance window.
const projectFindingScaleHistorySQL = `INSERT INTO finding_source_history (
 project_id,receipt_id,history_id,kind,run_id,operations
)
SELECT $1, seed.receipt_id,
 $3::text||'operations.'||translate(rtrim(encode(sha256(convert_to('scale-'||n::text,'UTF8')),'base64'),'='),'+/','-_'),
 'operations','scale-'||n::text,
 '[{"ref":{"namespace":"finding-materials","name":"call","revision":"exact"},"mediaType":"application/vnd.contractor.operation+json","digest":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","sizeBytes":5}]'::jsonb
 FROM finding_source_history seed CROSS JOIN generate_series(1,10000) n
 WHERE seed.project_id=$1 AND seed.history_id=$2`
