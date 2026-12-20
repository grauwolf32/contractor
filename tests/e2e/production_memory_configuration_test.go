//go:build e2e

package e2e

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configload/configloadtest"
	"go.yaml.in/yaml/v4"
)

func TestProductionMemoryConfigurationStaging(t *testing.T) {
	assertProductionMemoryCatalog(t)
	for _, configured := range []bool{true, false} {
		name := "configured instructions"
		if !configured {
			name = "summarizer instructions omitted"
		}
		t.Run(name, func(t *testing.T) {
			source := t.TempDir()
			configRoot := filepath.Join(source, "configs")
			if err := os.CopyFS(configRoot, os.DirFS(filepath.Join(repoRoot(t), "configs"))); err != nil {
				t.Fatal(err)
			}
			// The shipped source was validated above. This private fixture
			// deliberately tests different instruction references.
			if err := os.Remove(filepath.Join(configRoot, "catalog.lock.json")); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(configRoot, "agent-templates/artifact_builder.yaml")
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			var document map[string]any
			if err := yaml.Unmarshal(data, &document); err != nil {
				t.Fatal(err)
			}
			spec := document["spec"].(map[string]any)
			// Different refs catch accidental hard-coded dependency paths; the
			// production process test separately uses the unmodified catalog.
			workerRef := "instructions/staging-worker.md"
			spec["instructions"] = map[string]any{"ref": workerRef}
			if err := os.WriteFile(filepath.Join(configRoot, workerRef), []byte("Worker: literal {state}, Unicode Ж\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			summarizer := spec["summarizer"].(map[string]any)
			if configured {
				ref := "instructions/staging-summarizer.md"
				summarizer["instructions"] = map[string]any{"ref": ref}
				if err := os.WriteFile(filepath.Join(configRoot, ref), []byte("Summarizer: preserve {state}, Unicode Ж\n"), 0o600); err != nil {
					t.Fatal(err)
				}
			} else {
				delete(summarizer, "instructions")
			}
			data, err = yaml.Marshal(document)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			fixture, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/production-memory/workflow.yaml"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(configRoot, "workflows", "artifact_report_memory.yaml"), fixture, 0600); err != nil {
				t.Fatal(err)
			}
			expectedCatalog, _, err := configload.LoadUnionReadOnly(configRoot, filepath.Join(t.TempDir(), "managed"))
			if err != nil {
				t.Fatal(err)
			}
			expected, err := configloadtest.AgentTemplate(expectedCatalog, "artifact_builder@1")
			if err != nil {
				t.Fatal(err)
			}
			if (expected.Summarizer.Instructions != nil) != configured {
				t.Fatal("source catalog did not preserve configured versus omitted instructions")
			}
			target := stageE2EConfiguration(t, filepath.Join(configRoot, "e2e"), filepath.Join(t.TempDir(), "configs"), "http://127.0.0.1:1/v1")
			stageProductionMemoryConfiguration(t, source, target)
			actualCatalog, _, err := configload.LoadUnionReadOnly(target, filepath.Join(t.TempDir(), "managed"))
			if err != nil {
				t.Fatal(err)
			}
			actual, err := configloadtest.AgentTemplate(actualCatalog, "artifact_builder@1")
			if err != nil {
				t.Fatal(err)
			}
			gateway := newSharedMemoryGateway("test-only")
			t.Cleanup(gateway.close)
			actualWorkflow, err := actualCatalog.Workflow("artifact-report-memory-fixture@1")
			if err != nil {
				t.Fatal(err)
			}
			expectedWorkflow, err := expectedCatalog.Workflow("artifact-report-memory-fixture@1")
			if err != nil {
				t.Fatal(err)
			}
			actualPolicy := actualWorkflow.Stages["copy"].ExecutionConfig.Agents["builder"].ModelPolicy
			expectedPolicy := expectedWorkflow.Stages["copy"].ExecutionConfig.Agents["builder"].ModelPolicy
			if !reflect.DeepEqual(actualPolicy, expectedPolicy) {
				t.Fatal("staging changed Workflow policy")
			}
			gateway.workerModel = actualPolicy.Model
			for _, marker := range []string{
				"MEMORY_STREAMLINE_FIRST_WORKER", "MEMORY_STREAMLINE_RETRY_WORKER",
				"MEMORY_STREAMLINE_CONTINUE_WORKER", "MEMORY_ROUTER_BUILDER_WORKER",
				"MEMORY_ROUTER_REVIEWER_WORKER", "Inspect the source and author the requested report",
			} {
				_, worker, err := gateway.sharedMemoryScenario(expectedPolicy.Model, marker)
				if err != nil || !worker {
					t.Fatalf("selected Worker model/context rejected: %v", err)
				}
				if _, _, err := gateway.sharedMemoryScenario(expectedPolicy.Model+"-wrong", marker); err == nil {
					t.Fatal("accepted an unselected Worker model")
				}
			}
			if !reflect.DeepEqual(actual, expected) {
				t.Fatal("staging changed the resolved production template, instructions or digests")
			}
		})
	}
}

// Read the shipped catalog only in this e2e fixture gate (AGENTS.md 2).
func assertProductionMemoryCatalog(t *testing.T) {
	t.Helper()
	root := filepath.Join(repoRoot(t), "configs")
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	t.Run("research-data", func(t *testing.T) {
		for _, selector := range []string{"research-data@1", "research-data@2"} {
			workflow, err := catalog.Workflow(selector)
			if err != nil {
				t.Fatal(err)
			}
			checkResearchMemory(t, workflow, selector == "research-data@2")
		}
	})
	direct, continuations := 0, 0
	for _, workflow := range catalog.Workflows() {
		for name, stage := range workflow.Stages {
			check := func(context *resolved.PlannerContextManagement, selection *resolved.ResolvedConsumerExecutionConfig) {
				t.Helper()
				if context == nil || context.Strategy != resolved.PlannerContextCompact ||
					context.Instructions.Ref != "instructions/planner-compaction.md" ||
					selection == nil || selection.CompactorModelPolicy == nil ||
					selection.CompactorModelPolicy.Ref.PolicyID != "compactor" || selection.CompactorModelPolicy.Ref.Version != "1" {
					t.Fatalf("%s@%s Stage %s has no shared Planner compaction policy", workflow.Ref.Name, workflow.Ref.Version, name)
				}
			}
			if stage.Planner.Selector() == resolved.StreamlinePlanner || stage.Planner.Selector() == resolved.RouterPlanner {
				check(stage.PlannerContextManagement, stage.ExecutionConfig.Planner)
				direct++
			}
			if stage.On.Summarized != nil && stage.On.Summarized.Escalate != nil {
				target := stage.On.Summarized.Escalate
				check(target.PlannerContextManagement, target.ExecutionConfig.Effective.Planner)
				continuations++
			}
		}
	}
	// Every published Workflow version retains explicit Planner compaction.
	const wantDirect, wantContinuations = 16, 43
	if direct != wantDirect || continuations != wantContinuations {
		t.Fatalf("modelled Planner coverage = %d direct/%d continuations, want %d/%d", direct, continuations, wantDirect, wantContinuations)
	}
	loaded := filepath.Join(t.TempDir(), "catalog")
	if err := os.CopyFS(loaded, os.DirFS(root)); err != nil {
		t.Fatal(err)
	}
	// Expanding native YAML references must preserve every normalized value,
	// instruction digest and model pin across the entire production catalog.
	entries, err := os.ReadDir(filepath.Join(loaded, "workflows"))
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".yaml" {
			continue
		}
		path := filepath.Join(loaded, "workflows", entry.Name())
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var value map[string]any
		if err := yaml.Unmarshal(data, &value); err != nil {
			t.Fatal(err)
		}
		expanded, err := yaml.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, expanded, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	inline, _, err := configload.LoadUnionReadOnly(loaded, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(catalog.Workflows(), inline.Workflows()) {
		t.Fatal("YAML references changed normalized Workflow behavior")
	}
	for _, name := range []string{"streamline_review_workflow.yaml", "router_openapi_workflow.yaml"} {
		data, err := os.ReadFile(filepath.Join(root, "examples", name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(loaded, "workflows", name), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := configload.UpdateCatalogLock(loaded, filepath.Join(t.TempDir(), "managed")); err != nil {
		t.Fatalf("Planner examples cannot use the shipped compactor policy: %v", err)
	}
}

func checkResearchMemory(t *testing.T, workflow resolved.ResolvedWorkflow, shared bool) {
	t.Helper()
	for _, name := range []string{"explore", "r1_plan", "r1_measure", "r2_plan", "r2_measure", "r3_plan", "r3_measure", "r1_early", "r2_early", "r3_early", "r3_last"} {
		binding, ok := workflow.Stages[name].Agents["worker"]
		if !ok || binding.Namespace != name {
			t.Fatalf("missing or misbound research Stage %s", name)
		}
		var want, got []string
		if shared {
			switch name {
			case "r1_plan", "r2_plan", "r3_plan":
				want = []string{"read_memory"}
			case "r1_measure", "r2_measure", "r3_measure":
				want = []string{"write_memory"}
			}
		}
		for _, selection := range binding.Template.Toolsets {
			if selection.Ref.ToolsetID == "memory-tools" {
				got = append(got, selection.Tools...)
			}
		}
		if !reflect.DeepEqual(got, want) || (want == nil) != (binding.MemoryNamespace == nil) || binding.MemoryNamespace != nil && *binding.MemoryNamespace != "journal" {
			t.Fatalf("unexpected Memory binding on %s@%s %s: tools=%v", workflow.Ref.Name, workflow.Ref.Version, name, got)
		}
	}
}
