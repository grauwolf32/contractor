package auditservice

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/operations"
	"github.com/grauwolf32/contractor/internal/operations/transform"
	postgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
)

// Produce both receipts through the real owners. The two tools sharing
// ordinary_at must give exactly the same priority as the hand-built tables.
func TestSharedPostgresResearchPrepareFromAcceptedSources(t *testing.T) {
	ctx := t.Context()
	f, publish := observationFixture(t)
	storage := artifactpgtest.NewStorage()
	service := artifacts.NewService(storage.Repository(f.pool))
	source, _ := service.Run(f.grant.RunID)
	fixture := func(name string) []byte {
		return contractstest.ReadFile(t, "internal", "artifactops", "testdata", "frontier", name+".json")
	}
	tree := fixture("tree")
	digest := contentdigest.Bytes(tree)
	save := func(name, id string, value int) contracts.ExactArtifact {
		data := fmt.Appendf(nil, `{"schema":"contractor.research.reading.v1","id":%q,"observed":%d,"treeDigest":%q}`, id, value, digest)
		written, err := source.Write(ctx, contracts.ArtifactRef{Namespace: f.grant.Namespace, Name: name}, artifacts.Payload{MediaType: "application/json", Data: data}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return contracts.ExactContent(written.Ref, "application/json", data)
	}
	low, at, over := save("low", "member_low", 0), save("at", "ordinary_at", 0), save("over", "ordinary_over", 0)
	record, err := f.service.RecordEvidence(ctx, f.grant, auditcontract.EvidenceSubmission{
		APIVersion: contracts.APIVersion, InvocationID: "document-read", SubmissionID: "ledger", ItemKey: auditcontract.ExecutionItemKey(0),
		Sources: []contracts.ArtifactRef{at.Ref, over.Ref}, Interpretation: "Both observed answers are zero.", TestedConditions: []string{}, Limitations: []string{},
	})
	if err != nil {
		t.Fatal(err)
	}
	fact, err := publish("receipt", low.Ref, record.SelectedSources[0].Ref)
	if err != nil {
		t.Fatal(err)
	}
	otherAt := save("disagree", "ordinary_at", 1)
	disagreement, err := publish("disagreement", low.Ref, otherAt.Ref)
	if err != nil {
		t.Fatal(err)
	}
	duplicate := save("duplicate", "member_low", 0)
	ambiguous, err := publish("ambiguous", low.Ref, duplicate.Ref, at.Ref)
	if err != nil {
		t.Fatal(err)
	}
	// The Run's latest source now disagrees with the exact accepted revision.
	if _, err := source.Write(ctx, contracts.ArtifactRef{Namespace: at.Ref.Namespace, Name: at.Ref.Name}, artifacts.Payload{MediaType: "text/plain", Data: []byte("changed")}, at.Ref.Revision); err != nil {
		t.Fatal(err)
	}
	root := configtest.CopyWithPolicies(t, "../config/testdata/valid")
	if err := os.CopyFS(root, os.DirFS("../config/testdata/research-prepare")); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	wf, err := catalog.ResolveRunWorkflow(ctx, "research-frontier@2", nil)
	if err != nil {
		t.Fatal(err)
	}
	const other = "another-research-project"
	if _, _, err := projectstore.NewPostgresStore(f.pool).Create(ctx, projectstore.CreateParams{
		ProjectID: other, OwnerID: f.audit.OwnerID, Kind: projectstore.KindProject, Name: other, IdempotencyKey: other, RequestDigest: contentdigest.Bytes([]byte(other)),
	}); err != nil {
		t.Fatal(err)
	}
	for _, variant := range []string{"valid", "capacity", "ambiguous", "conflict", "unselected", "wrong-record", "missing-execution", "missing-audit", "wrong-receipt", "foreign-fact", "foreign-audit", "forged-input"} {
		t.Run(variant, func(t *testing.T) {
			id := "prepare-" + variant
			project := f.audit.ProjectID
			factID, sourceDigest, recordDigest := fact.ReceiptID, over.Digest, record.Material.Digest
			auditID, executionID := f.audit.AuditID, f.execution.ExecutionID
			atDigest := at.Digest
			switch variant {
			case "ambiguous":
				factID = ambiguous.ReceiptID
			case "conflict":
				factID, atDigest = disagreement.ReceiptID, otherAt.Digest
			case "unselected":
				sourceDigest = low.Digest
			case "wrong-record":
				recordDigest = at.Digest
			case "missing-execution":
				executionID = "absent"
			case "missing-audit":
				auditID = "absent"
			case "wrong-receipt":
				factID = "absent"
			case "foreign-fact", "foreign-audit":
				project = other
			}
			facts := []map[string]string{
				{"receiptId": factID, "sourceDigest": low.Digest},
				{"receiptId": factID, "sourceDigest": atDigest},
			}
			if variant == "capacity" {
				for len(facts) < artifactops.MaxTreeQuestions-2 {
					facts = append(facts, facts[0])
				}
			}
			if variant == "foreign-audit" {
				facts = facts[:0]
			}
			raw, err := json.Marshal(map[string]any{
				"schema": "contractor.research.selection.v1", "treeDigest": digest, "facts": facts,
				"audit": map[string]any{
					"auditId": auditID, "executionId": executionID,
					"evidence": []map[string]string{
						{"recordDigest": recordDigest, "sourceDigest": at.Digest},
						{"recordDigest": recordDigest, "sourceDigest": sourceDigest},
					},
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			var want map[string][]byte
			if variant == "valid" || variant == "capacity" {
				want = map[string][]byte{}
				for _, k := range []string{"facts", "evidence"} {
					var b bytes.Buffer
					if err := json.Compact(&b, fixture(k)); err != nil {
						t.Fatal(err)
					}
					want[k] = b.Bytes()
				}
				want["frontier"], err = artifactops.ResearchFrontier(tree, fixture("facts"), fixture("evidence"))
				if err != nil {
					t.Fatal(err)
				}
			}
			runResearchStages(t, f, wf, project, id, variant == "forged-input", []string{wf.EntryStage, "rank"}, map[string][]byte{"tree": tree, "selection": raw}, want)

		})
	}
}

func runResearchStages(t *testing.T, f judgmentFixture, wf resolved.ResolvedWorkflow, project, id string, forged bool, stages []string, inputs, want map[string][]byte) {
	t.Helper()
	ctx := t.Context()
	storage := artifactpgtest.NewStorage()
	service := artifacts.NewService(storage.Repository(f.pool))
	registry, err := operations.NewRegistry(transform.Modules(f.pool, storage, nil)...)
	if err != nil {
		t.Fatal(err)
	}
	runs := runstore.NewPostgresStore(f.pool, storage)
	encoded, _ := json.Marshal(wf)
	_, err = runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{RunID: id, OwnerID: f.audit.OwnerID, ProjectID: &project, LaneClass: resolved.LaneClassTool, WorkflowName: wf.Ref.Name, WorkflowVersion: wf.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: encoded, Parameters: map[string]string{}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()})
	if err != nil {
		t.Fatal(err)
	}
	runScope, _ := artifacts.RunScope(id)
	proj, _ := artifacts.ProjectScope(project)
	local, _ := service.Run(id)
	available := map[string]contracts.ArtifactRef{}
	for name, data := range inputs {
		if name == "selection" && forged {
			v, err := service.Create(ctx, runScope, contracts.ArtifactRef{Namespace: "inputs", Name: name}, artifacts.Payload{MediaType: "application/json", Data: data})
			if err != nil {
				t.Fatal(err)
			}
			available[name] = v.Ref
			continue
		}
		src, err := service.Create(ctx, proj, contracts.ArtifactRef{Namespace: id, Name: name}, artifacts.Payload{MediaType: "application/json", Data: data})
		if err != nil {
			t.Fatal(err)
		}
		fork, err := service.Fork(ctx, artifacts.Fork{Source: proj, SourceRef: src.Ref, Target: runScope, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: name}, Kind: artifacts.LineageInputFork})
		if err != nil {
			t.Fatal(err)
		}
		available[name] = fork.TargetRef
	}
	if _, err := runs.TransitionRun(ctx, id, runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"}); err != nil {
		t.Fatal(err)
	}
	claim := "claim-" + id
	if _, err := runs.ClaimRunnableRun(ctx, claim, time.Minute, nil, resolved.LaneClassTool); err != nil {
		t.Fatal(err)
	}
	if _, err := runs.TransitionRun(ctx, id, runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"}); err != nil {
		t.Fatal(err)
	}
	for _, name := range stages {
		spec := wf.Stages[name]
		stageID := id + "-" + name
		c := operations.Call{RunID: id, StageExecutionID: stageID, ClaimID: claim, Arguments: map[string]any{}, Inputs: map[string]contracts.ArtifactRef{}, Outputs: map[string]contracts.ArtifactRef{}}
		pins := map[string]runstore.PinnedContextArtifact{}
		for k := range spec.Context.Artifacts {
			ref := available[k]
			pins[k] = runstore.PinnedContextArtifact{Required: true, Artifact: &ref}
			c.Inputs[k] = ref
		}
		for k, v := range spec.Result.Artifacts {
			c.Outputs[k] = contracts.ArtifactRef{Namespace: v.From.Namespace, Name: v.From.Name}
		}
		body, _ := json.Marshal(spec)
		_, err := runs.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{StageExecutionID: stageID, RunID: id, StageName: name, Attempt: 1, LaneClass: resolved.LaneClassTool, StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: body, StageContextSchemaVersion: contracts.APIVersion, StageContext: runstore.StageContextSnapshot{Parameters: map[string]string{}, Artifacts: pins}})
		if err != nil {
			t.Fatal(err)
		}
		err = postgres.InTx(ctx, f.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
			store := runstore.NewPostgresTxStore(tx, storage)
			if _, err := store.LockRunState(ctx, id, runstore.RunRunning); err != nil {
				return err
			}
			if _, err := store.LockStageState(ctx, id, stageID, runstore.StagePreparing); err != nil {
				return err
			}
			if _, err := store.MarkStageAdmitted(ctx, stageID); err != nil {
				return err
			}
			_, err := store.StartStageOperation(ctx, id, stageID, claim)
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		got, err := registry.Run(ctx, spec.Operation.Ref, c)
		if want == nil {
			var failure *operations.Failure
			if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
				t.Fatalf("expected permanent failure: %v", err)
			}
			for _, r := range c.Outputs {
				if _, err := local.Metadata(ctx, r); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatalf("partial output %v", err)
				}
			}
			return
		}
		if err != nil {
			t.Fatal(name, err)
		}
		again, err := registry.Run(ctx, spec.Operation.Ref, c)
		if err != nil {
			t.Fatal(err)
		}
		for k := range spec.Result.Artifacts {
			ref := got.Artifacts[k]
			if !ref.SameExact(again.Artifacts[k]) {
				t.Fatal("replay changed", k)
			}
			r, err := local.Read(ctx, ref)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(want[k], r.Payload.Data) {
				t.Fatalf("%s changed: %s", k, r.Payload.Data)
			}
			available[k] = ref
		}
		if err := runs.EnterFinalizing(ctx, runstore.EnterFinalizingParams{
			StageExecutionID: stageID, ResultSchemaVersion: contracts.APIVersion, Candidate: got,
			FinalizationID: stageID + "-finish", Deadline: time.Now().Add(time.Minute), Reason: runstore.Reason{Code: "result"},
		}); err != nil {
			t.Fatal(err)
		}
		if err := runs.CompleteStageResult(ctx, stageID, contracts.APIVersion, got); err != nil {
			t.Fatal(err)
		}
	}
}

func TestSharedPostgresResearchRegistry(t *testing.T) {
	ctx := t.Context()
	f := newJudgmentFixture(t, 1, true)
	audit, err := f.service.Get(ctx, f.audit.OwnerID, f.audit.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	page, err := f.service.Hypotheses(ctx, auditstore.ListHypothesesParams{OwnerID: audit.OwnerID, AuditID: audit.AuditID, Limit: 16})
	if err != nil || len(page.Items) != 1 {
		t.Fatalf("registry fixture: %d %v", len(page.Items), err)
	}
	h := page.Items[0].Document
	fields := map[string]string{"amount": "order total"}
	expected, err := (artifactops.ResearchRegistry{Schema: "contractor.research.registry.v1", AuditID: audit.AuditID, AuditRevision: audit.Revision, Fields: fields, Hypotheses: []artifactops.RegistryVersion{{Key: "H1", ID: h.ID, Revision: h.Revision, Statement: h.Statement, Scope: h.Scope}}}).Encode()
	if err != nil {
		t.Fatal(err)
	}
	var definitions map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &definitions); err != nil {
		t.Fatal(err)
	}
	root := configtest.CopyWithPolicies(t, "../config/testdata/valid")
	if err := os.WriteFile(filepath.Join(root, "workflows", "registry.yaml"), []byte(definitions[contracts.RegistrySnapshot]), 0600); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	wf, err := catalog.ResolveRunWorkflow(ctx, contracts.RegistrySnapshot, nil)
	if err != nil {
		t.Fatal(err)
	}
	const other = "different-project"
	if _, _, err := projectstore.NewPostgresStore(f.pool).Create(ctx, projectstore.CreateParams{ProjectID: other, OwnerID: audit.OwnerID, Kind: projectstore.KindProject, Name: other, IdempotencyKey: other, RequestDigest: contentdigest.Bytes([]byte(other))}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []string{"valid", "foreign", "stale", "forged"} {
		t.Run(tc, func(t *testing.T) {
			project, rev := audit.ProjectID, audit.Revision
			var want map[string][]byte
			switch tc {
			case "valid":
				want = map[string][]byte{"registry": expected}
			case "foreign":
				project = other
			case "stale":
				rev++
			}
			selection, err := json.Marshal(map[string]any{"schema": "contractor.research.registry-selection.v1", "auditId": audit.AuditID, "auditRevision": rev, "fields": fields})
			if err != nil {
				t.Fatal(err)
			}
			runResearchStages(t, f, wf, project, "snapshot-"+tc, tc == "forged", []string{wf.EntryStage}, map[string][]byte{"selection": selection}, want)
		})
	}
}

func TestSharedPostgresResearchTable(t *testing.T) {
	ctx := t.Context()
	f, publish := observationFixture(t)
	service := artifacts.NewService(artifactpgtest.NewStorage().Repository(f.pool))
	source, err := service.Run(f.grant.RunID)
	if err != nil {
		t.Fatal(err)
	}
	read := func(k string) []byte {
		return contractstest.ReadFile(t, "api", "testdata", "research-table", k+".json")
	}
	data, err := artifactops.PredictResearch(read("registry"), read("vocabulary"), read("rules"), read("menu"))
	if err != nil {
		t.Fatal(err)
	}
	pin := contentdigest.Bytes(data)
	save := func(id, value string) (contracts.ExactArtifact, []byte) {
		raw := fmt.Appendf(nil, `{"schema":"contractor.research.answer.v1","id":%q,"observed":%q,"treeDigest":%q}`, id, value, pin)
		written, err := source.Write(ctx, contracts.ArtifactRef{Namespace: f.grant.Namespace, Name: id}, artifacts.Payload{MediaType: "application/json", Data: raw}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return contracts.ExactContent(written.Ref, "application/json", raw), raw
	}
	a, hard := save("priority", "air")
	b, soft := save("routine", "rail")
	record, err := f.service.RecordEvidence(ctx, f.grant, auditcontract.EvidenceSubmission{
		APIVersion: contracts.APIVersion, InvocationID: "document-read", SubmissionID: "dispatch", ItemKey: auditcontract.ExecutionItemKey(0),
		Sources: []contracts.ArtifactRef{b.Ref}, Interpretation: "The routine parcel travelled by rail.", TestedConditions: []string{}, Limitations: []string{},
	})
	if err != nil {
		t.Fatal(err)
	}
	fact, err := publish("receipt", a.Ref, record.SelectedSources[0].Ref)
	if err != nil {
		t.Fatal(err)
	}
	root := configtest.CopyWithPolicies(t, "../config/testdata/valid")
	var defs map[string]string
	if err = json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &defs); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(root, "workflows", "compare.yaml"), []byte(defs[contracts.ComparePredictions]), 0600); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	wf, err := catalog.ResolveRunWorkflow(ctx, contracts.ComparePredictions, nil)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(map[string]any{"schema": "contractor.research.selection.v1", "treeDigest": pin,
		"facts": []map[string]string{{"receiptId": fact.ReceiptID, "sourceDigest": a.Digest}, {"receiptId": fact.ReceiptID, "sourceDigest": b.Digest}},
		"audit": map[string]any{"auditId": f.audit.AuditID, "executionId": f.execution.ExecutionID,
			"evidence": []map[string]string{{"recordDigest": record.Material.Digest, "sourceDigest": b.Digest}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	want, err := artifactops.CompareResearch(data, [][]byte{hard}, [][]byte{soft})
	if err != nil || !bytes.Contains(want, []byte(`"observations":2`)) || !bytes.Contains(want, []byte(`"choice":"remote"`)) {
		t.Fatal(string(want), err)
	}
	inputs := map[string][]byte{"tree": data, "selection": raw}
	runResearchStages(t, f, wf, f.audit.ProjectID, "compare-normal", false, []string{wf.EntryStage}, inputs, map[string][]byte{"comparison": want})
	runResearchStages(t, f, wf, f.audit.ProjectID, "compare-forged", true, []string{wf.EntryStage}, inputs, nil)
}
