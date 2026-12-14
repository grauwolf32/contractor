package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

func TestAuxiliaryInheritanceFollowsEachWorkerAndKeepsBudgetAndCatalog(t *testing.T) {
	root, models := modelSelectionFixture(t)
	replaceFile(t, filepath.Join(root, "workflows/artifact_copy.yaml"), "      summarizerModelPolicy: summarizer@1\n", "")
	manager := configuredModelManager(t, root, &memoryModelSettings{})
	catalog, err := manager.Snapshot().Workflow("artifact-copy@1")
	if err != nil {
		t.Fatal(err)
	}
	lookup := developmentCredentialLookup(t, manager.Snapshot())
	before, err := manager.ResolveRunWorkflow(t.Context(), "artifact-copy@1", lookup)
	if err != nil {
		t.Fatal(err)
	}
	info, err := manager.GetModelSelection(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manager.ReplaceModelSelection(t.Context(), settingsstore.ModelSelectionValue{
		DefaultModel: "fixture-a", Roles: map[string]string{"worker": "fixture-b"},
	}, 1, info.CatalogDigest); err != nil {
		t.Fatal(err)
	}
	after, err := manager.ResolveRunWorkflow(t.Context(), "artifact-copy@1", lookup)
	if err != nil {
		t.Fatal(err)
	}
	left, right := before.Stages["copy"].ExecutionConfig.Agents["builder"], after.Stages["copy"].ExecutionConfig.Agents["builder"]
	if right.ModelPolicy.Ref.PolicyID != strings.TrimSuffix(models[1].Policies["worker"], "@1") ||
		right.SummarizerModelPolicy.InferencePolicy().Ref != right.ModelPolicy.Ref ||
		left.SummarizerModelPolicy.InferencePolicy().Ref != left.ModelPolicy.Ref ||
		left.SummarizerModelPolicy.Ref != right.SummarizerModelPolicy.Ref ||
		left.SummarizerModelPolicy.MaxOutputTokens != right.SummarizerModelPolicy.MaxOutputTokens {
		t.Fatal("inheritance did not follow the individual Worker while retaining its auxiliary budget")
	}
	fresh, _ := manager.Snapshot().Workflow("artifact-copy@1")
	if !reflect.DeepEqual(fresh, catalog) || fresh.Ref != after.Ref {
		t.Fatal("new execution changed catalog identity")
	}
	encoded, err := resolved.EncodeResolvedWorkflowSnapshot(before)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := resolved.DecodeResolvedWorkflowSnapshot(encoded)
	if err != nil || !reflect.DeepEqual(decoded, before) {
		t.Fatalf("snapshot roundtrip: %v", err)
	}
	if _, err := manager.ResolvePinnedRunWorkflow(t.Context(), decoded, lookup); err != nil {
		t.Fatal(err)
	}
	decoded.Stages["copy"].ExecutionConfig.Agents["builder"].SummarizerModelPolicy.ModelSource.Model = "tampered"
	if _, err := manager.ResolvePinnedRunWorkflow(t.Context(), decoded, lookup); err == nil {
		t.Fatal("source drift accepted")
	}
}

func TestWorkerAndPlannerDefaultCompactorInheritParent(t *testing.T) {
	for _, planner := range []bool{false, true} {
		t.Run(map[bool]string{false: "worker", true: "planner"}[planner], func(t *testing.T) {
			root := copyCoreFixture(t, "context-compaction")
			file, selector, stageName := filepath.Join(root, compactWorkflowPath), "compact-copy@1", "copy"
			if planner {
				root = compactionFixture(t)
				file, selector, stageName = compactingWorkflowPath(root), compactingSelector, "review"
			}
			replaceFile(t, filepath.Join(root, "model-policies/test-compactor.yaml"), "name: test-compactor", "name: compactor")
			replaceFile(t, file, "      compactorModelPolicy: test-compactor@1\n", "")
			snapshot := mustLoad(t, root)
			workflow, err := snapshot.ResolveRunWorkflow(t.Context(), selector, developmentCredentialLookup(t, snapshot))
			if err != nil {
				t.Fatal(err)
			}
			selection := workflow.Stages[stageName].ExecutionConfig.Agents["builder"]
			if planner {
				selection = *workflow.Stages[stageName].ExecutionConfig.Planner
			}
			if selection.CompactorModelPolicy == nil || selection.CompactorModelPolicy.ModelSource == nil || selection.CompactorModelPolicy.InferencePolicy().Ref != selection.ModelPolicy.Ref {
				t.Fatal("compactor did not inherit")
			}
			if _, err := snapshot.ResolvePinnedRunWorkflow(t.Context(), workflow, developmentCredentialLookup(t, snapshot)); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestInheritedSummaryDoesNotRequireSeparateProfileRole(t *testing.T) {
	root, models := modelSelectionFixture(t)
	delete(models[0].Policies, "summarizer")
	if err := os.Remove(filepath.Join(root, "model-policies/summarizer_fixture_a.yaml")); err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(fixtureModelCatalog(models, settingsstore.ModelSelectionValue{DefaultModel: "fixture-a", Roles: map[string]string{}}))
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(root, "model-selection.json"), body)
	manager := configuredModelManager(t, root, &memoryModelSettings{})
	if _, err := manager.ResolveRunWorkflow(t.Context(), "artifact-copy@1", developmentCredentialLookup(t, manager.Snapshot())); err != nil {
		t.Fatal(err)
	}
	info, err := manager.GetModelSelection(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manager.ReplaceModelSelection(t.Context(), settingsstore.ModelSelectionValue{DefaultModel: "fixture-a", Roles: map[string]string{"summarizer": "fixture-a"}}, 1, info.CatalogDigest); err == nil {
		t.Fatal("unsupported explicit summary role accepted")
	}
}

func TestAuxiliaryInheritanceAcrossParentAndAuxiliaryEscalationOverrides(t *testing.T) {
	for _, planner := range []bool{false, true} {
		for _, auxiliary := range []string{"", "compactor@1", "explicit-compactor@1"} {
			t.Run(map[bool]string{false: "worker", true: "planner"}[planner]+"/"+auxiliary, func(t *testing.T) {
				root := copyCoreFixture(t, "context-compaction")
				file, selector, stageName := filepath.Join(root, compactWorkflowPath), "compact-copy@1", "copy"
				parentFile, parentID := "test-compact-worker.yaml", "test-compact-worker"
				if planner {
					root = compactionFixture(t)
					file, selector, stageName = compactingWorkflowPath(root), compactingSelector, "review"
					parentFile, parentID = "test-window-planner.yaml", "test-window-planner"
				}
				parent := string(readFile(t, filepath.Join(root, "model-policies", parentFile)))
				parent = strings.Replace(parent, "name: "+parentID, "name: another-parent", 1)
				writeFile(t, filepath.Join(root, "model-policies/another-parent.yaml"), []byte(parent))
				budget := string(readFile(t, filepath.Join(root, "model-policies/test-compactor.yaml")))
				writeFile(t, filepath.Join(root, "model-policies/compactor.yaml"), []byte(strings.Replace(budget, "name: test-compactor", "name: compactor", 1)))
				writeFile(t, filepath.Join(root, "model-policies/explicit-compactor.yaml"), []byte(strings.Replace(budget, "name: test-compactor", "name: explicit-compactor", 1)))
				replaceFile(t, file, "compactorModelPolicy: test-compactor@1", "compactorModelPolicy: compactor@1")
				fields := "modelPolicy: another-parent@1"
				if auxiliary != "" {
					fields += ", compactorModelPolicy: " + auxiliary
				}
				selection := "              agents:\n                builder: {" + fields + "}\n"
				if planner {
					selection = "              planner: {" + fields + "}\n"
				}
				replaceFile(t, file, "        failed:\n          fail: {}", "        failed:\n          escalate:\n            maxAttempts: 1\n            executionConfig:\n"+selection+"            then: {fail: {}}")
				snapshot := mustLoad(t, root)
				workflow, err := snapshot.ResolveRunWorkflow(t.Context(), selector, developmentCredentialLookup(t, snapshot))
				if err != nil {
					t.Fatal(err)
				}
				effective := workflow.Stages[stageName].On.Failed.Escalate.ExecutionConfig.Effective
				consumer := effective.Agents["builder"]
				if planner {
					consumer = *effective.Planner
				}
				if auxiliary == "explicit-compactor@1" {
					if consumer.CompactorModelPolicy.ModelSource != nil || consumer.CompactorModelPolicy.Ref.PolicyID != "explicit-compactor" {
						t.Fatal("explicit compactor changed")
					}
				} else if consumer.CompactorModelPolicy.ModelSource == nil || consumer.CompactorModelPolicy.InferencePolicy().Ref != consumer.ModelPolicy.Ref || consumer.ModelPolicy.Ref.PolicyID != "another-parent" {
					t.Fatal("compactor did not follow escalated parent")
				}
				encoded, err := resolved.EncodeResolvedWorkflowSnapshot(workflow)
				if err != nil {
					t.Fatal(err)
				}
				decoded, err := resolved.DecodeResolvedWorkflowSnapshot(encoded)
				if err != nil || !reflect.DeepEqual(decoded, workflow) {
					t.Fatalf("frozen escalation roundtrip: %v", err)
				}
			})
		}
	}
}
