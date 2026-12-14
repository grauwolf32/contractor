package config

import (
	"errors"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

// The two authoring examples go through startup, managed publication, deployment
// selection and replay. Only their identity and the source of the selection may differ.
func TestAuxiliaryAuthoringExamples(t *testing.T) {
	root, _ := modelSelectionFixture(t)
	managed := filepath.Join(t.TempDir(), "managed")
	example := func(name string) string {
		return string(readFile(t, filepath.Join("testdata/auxiliary-defaults", name+".yaml")))
	}
	explicit, omitted := example("explicit"), example("inherited")
	writeFile(t, filepath.Join(root, "workflows/example.yaml"), []byte(explicit))
	manager := newTestManager(t, root, managed, ManagerOptions{})
	if err := manager.ConfigureModelSelection(t.Context(), &memoryModelSettings{}); err != nil {
		t.Fatal(err)
	}
	request := PublicationRequest{Kind: configurationWorkflows, IdempotencyKey: "inherited", ManifestYAML: omitted}
	result, err := manager.Publish(t.Context(), request)
	if err != nil || result.Replayed {
		t.Fatalf("publish: %v", err)
	}
	// Same logical settings under one name still have different provenance.
	changed := request
	changed.IdempotencyKey = "explicit"
	changed.ManifestYAML = strings.Replace(explicit, "example-explicit", "example-inherited", 1)
	if _, err := manager.Publish(t.Context(), changed); !errors.Is(err, ErrPublicationConflict) {
		t.Fatalf("changed declaration replayed: %v", err)
	}
	credentials := developmentCredentialLookup(t, manager.Snapshot())
	pair := func() resolved.ResolvedWorkflow {
		t.Helper()
		a, err := manager.ResolveRunWorkflow(t.Context(), "example-explicit@1", credentials)
		if err != nil {
			t.Fatal(err)
		}
		b, err := manager.ResolveRunWorkflow(t.Context(), "example-inherited@1", credentials)
		if err != nil {
			t.Fatal(err)
		}
		a.Ref = b.Ref
		left, err := contentdigest.JSON(a)
		if err != nil {
			t.Fatal(err)
		}
		right, err := contentdigest.JSON(b)
		if err != nil || left == right {
			t.Fatal("origin missing from digest")
		}
		first, second := a.Stages["copy"], b.Stages["copy"]
		for _, cfg := range [][2]resolved.ResolvedStageExecutionConfig{
			{first.ExecutionConfig, second.ExecutionConfig},
			{first.On.Summarized.Escalate.ExecutionConfig.Effective, second.On.Summarized.Escalate.ExecutionConfig.Effective},
		} {
			x, y := cfg[0].Agents["builder"], cfg[1].Agents["builder"]
			if x.SummarizerModelPolicy == nil || x.Origins.SummarizerModelPolicy != "workflow.executionConfig.stages.copy.agents.builder" || y.Origins.SummarizerModelPolicy != "default.summarizer@1" {
				t.Fatalf("unexpected origins: %+v %+v", x.Origins, y.Origins)
			}
			x.Origins = y.Origins
			cfg[0].Agents["builder"] = x
		}
		if !reflect.DeepEqual(a, b) {
			t.Fatal("omission changed a route, budget, context strategy or continuation")
		}
		return b
	}
	pinned := pair()
	info, err := manager.GetModelSelection(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manager.ReplaceModelSelection(t.Context(), settingsstore.ModelSelectionValue{DefaultModel: "fixture-a", Roles: map[string]string{"worker": "fixture-b"}}, 1, info.CatalogDigest); err != nil {
		t.Fatal(err)
	}
	fresh := pair()
	if fresh.Stages["copy"].ExecutionConfig.Agents["builder"].ModelPolicy.Ref == pinned.Stages["copy"].ExecutionConfig.Agents["builder"].ModelPolicy.Ref {
		t.Fatal("fixture did not change model")
	}
	replay, err := manager.ResolvePinnedRunWorkflow(t.Context(), pinned, credentials)
	if err != nil || !reflect.DeepEqual(replay, pinned) {
		t.Fatalf("old pin changed: %v", err)
	}
}

func TestAuxiliaryDefaultRequiresCanonicalPolicy(t *testing.T) {
	root, _ := summaryWorkflowFixture(t)
	manager := newTestManager(t, root, filepath.Join(t.TempDir(), "managed"), ManagerOptions{})
	// This catalog installs terminal_summarizer@1 but has no summarizer@1.
	request := workflowPublication(t, "no-default")
	request.ManifestYAML = strings.Replace(request.ManifestYAML, "modelPolicy: worker@1", "modelPolicy: test-worker@1", 1)
	if _, err := manager.Publish(t.Context(), request); !errors.Is(err, ErrInvalidPublication) || !strings.Contains(err.Error(), "requires summarizer@1") {
		t.Fatalf("unexpected missing-default result: %v", err)
	}
	request.ManifestYAML = strings.Replace(request.ManifestYAML, "    workers:", "    workers:\n      summarizerModelPolicy: terminal_summarizer@1", 1)
	result, err := manager.Publish(t.Context(), request)
	if err != nil {
		t.Fatal(err)
	}
	selected := result.Resource.Body.(resolved.ResolvedWorkflow).Stages["copy"].ExecutionConfig.Agents["builder"]
	if selected.SummarizerModelPolicy.Ref.PolicyID != "terminal_summarizer" {
		t.Fatal("custom policy lost")
	}
}

func TestAuxiliaryContinuationCompactorOmission(t *testing.T) {
	root, file := summaryCompactionWorkflowFixture(t)
	policy := string(readFile(t, filepath.Join(root, "model-policies/test-compactor.yaml")))
	writeFile(t, filepath.Join(root, "model-policies/compactor.yaml"), []byte(strings.Replace(policy, "name: test-compactor", "name: compactor", 1)))
	replaceFile(t, file, "compactorModelPolicy: test-compactor@1", "compactorModelPolicy: compactor@1")
	resolve := func() resolved.ResolvedWorkflow {
		t.Helper()
		snapshot := mustLoad(t, root)
		w, err := snapshot.ResolveRunWorkflow(t.Context(), "artifact-copy@1", developmentCredentialLookup(t, snapshot))
		if err != nil {
			t.Fatal(err)
		}
		return w
	}
	explicit := resolve()
	replaceFile(t, file, "                compactorModelPolicy: compactor@1\n", "")
	omitted := resolve()
	if !reflect.DeepEqual(explicit, omitted) {
		t.Fatal("implicit continuation compactor changed the effective Workflow")
	}
}

func TestSimplifiedModelAuthoringPreservesExplicitReset(t *testing.T) {
	root, _ := modelSelectionFixture(t)
	body := string(readFile(t, "testdata/auxiliary-defaults/reset.yaml"))
	writeFile(t, filepath.Join(root, "workflows/reset.yaml"), []byte(body))
	body = strings.Replace(body, "example-reset", "without-reset", 1)
	body = strings.Replace(body, "    stages:\n      copy:\n        agents:\n          builder: {summarizerModelPolicy: summarizer@1}\n", "", 1)
	writeFile(t, filepath.Join(root, "workflows/without-reset.yaml"), []byte(body))
	manager := configuredModelManager(t, root, &memoryModelSettings{})
	for selector, want := range map[string]string{"example-reset@1": "fixture-a", "without-reset@1": "fixture-b"} {
		w, err := manager.ResolveRunWorkflow(t.Context(), selector, developmentCredentialLookup(t, manager.Snapshot()))
		if err != nil {
			t.Fatal(err)
		}
		s := w.Stages["copy"]
		for _, cfg := range []resolved.ResolvedStageExecutionConfig{s.ExecutionConfig, s.On.Summarized.Escalate.ExecutionConfig.Effective} {
			worker := cfg.Agents["builder"]
			route := manager.modelSelection.catalog.InferenceRoutes[worker.SummarizerModelPolicy.InferencePolicy().Model]
			if route.Profile != want {
				t.Fatalf("%s: got %q, want %q", selector, route.Profile, want)
			}
		}
	}
}
