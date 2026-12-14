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
	registry, err := operations.NewRegistry(transform.Modules(f.pool, storage)...)
	if err != nil {
		t.Fatal(err)
	}
	runs := runstore.NewPostgresStore(f.pool, storage)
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
			encoded, _ := json.Marshal(wf)
			_, err = runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{RunID: id, OwnerID: f.audit.OwnerID, ProjectID: &project, LaneClass: resolved.LaneClassTool, WorkflowName: wf.Ref.Name, WorkflowVersion: wf.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: encoded, Parameters: map[string]string{}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()})
			if err != nil {
				t.Fatal(err)
			}
			runScope, _ := artifacts.RunScope(id)
			proj, _ := artifacts.ProjectScope(project)
			local, _ := service.Run(id)
			available := map[string]contracts.ArtifactRef{}
			for name, data := range map[string][]byte{"tree": tree, "selection": raw} {
				if name == "selection" && variant == "forged-input" {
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
			for _, name := range []string{wf.EntryStage, "rank"} {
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
				if variant != "valid" && variant != "capacity" {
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
					var want []byte
					if k == "frontier" {
						want, err = artifactops.ResearchFrontier(tree, fixture("facts"), fixture("evidence"))
						if err != nil {
							t.Fatal(err)
						}
					} else {
						var b bytes.Buffer
						if err := json.Compact(&b, fixture(k)); err != nil {
							t.Fatal(err)
						}
						want = b.Bytes()
					}
					if !bytes.Equal(want, r.Payload.Data) {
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
		})
	}
}
