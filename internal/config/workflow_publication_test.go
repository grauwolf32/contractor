package config

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/apierror"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload/configloadtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func workflowPublication(t *testing.T, name string) PublicationRequest {
	t.Helper()
	data := readFile(t, filepath.Join(coreFixtureRoot, "workflows/artifact_copy.yaml"))
	return PublicationRequest{Kind: configurationWorkflows, ManifestYAML: strings.Replace(string(data), "name: artifact-copy", "name: "+name, 1), IdempotencyKey: name}
}

func TestWorkflowPublicationReplayRestartAndRecovery(t *testing.T) {
	for _, fault := range []bool{false, true} {
		t.Run(fmt.Sprint(fault), func(t *testing.T) {
			root, managed := copyCoreFixture(t), filepath.Join(t.TempDir(), "managed")
			failed := false
			manager := newTestManager(t, root, managed, ManagerOptions{AfterDurablePublish: func(ConfigurationResource) error {
				if fault && !failed {
					failed = true
					return errors.New("lost after link")
				}
				return nil
			}})
			before := manager.Snapshot()
			request := workflowPublication(t, "published-copy")
			if issue, err := manager.ValidateWorkflowDraft(request.ManifestYAML); err != nil || issue != nil || manager.Snapshot() != before || failed {
				t.Fatalf("validation wrote a version or rejected the document: %+v %v", issue, err)
			}
			invalid := strings.Replace(request.ManifestYAML, "artifact_builder@1", "not-installed@1", 1)
			if issue, err := manager.ValidateWorkflowDraft(invalid); err != nil || issue == nil || manager.Snapshot() != before || failed {
				t.Fatalf("invalid check: %+v %v", issue, err)
			}
			if entries, err := os.ReadDir(filepath.Join(managed, "workflows")); err != nil || len(entries) != 0 {
				t.Fatalf("validation files: %v %v", entries, err)
			}

			result, err := manager.Publish(t.Context(), request)
			if fault {
				if err == nil || manager.Snapshot() != before {
					t.Fatal("fault swapped snapshot")
				}
				result, err = manager.Publish(t.Context(), request)
			}
			if err != nil {
				t.Fatal(err)
			}
			if result.Resource.Source != ConfigurationSourceManaged {
				t.Fatal(result)
			}
			if _, err := manager.Workflow("published-copy@1"); err != nil {
				t.Fatal(err)
			}
			request.ManifestYAML = "# formatting\n" + request.ManifestYAML
			replay, err := manager.Publish(t.Context(), request)
			if err != nil || !replay.Replayed {
				t.Fatalf("replay %+v %v", replay, err)
			}
			restarted := newTestManager(t, root, managed, ManagerOptions{PublicationKeys: manager.publicationKeys})
			if !snapshotsEqual(manager.Snapshot(), restarted.Snapshot()) {
				t.Fatal("restart differs")
			}
			replay, err = restarted.Publish(t.Context(), request)
			if err != nil || !replay.Replayed {
				t.Fatalf("restart replay: %+v %v", replay, err)
			}
			changed := request
			changed.ManifestYAML = strings.Replace(changed.ManifestYAML, "Copy the source artifact", "Change the source artifact", 1)
			if _, err := restarted.Publish(t.Context(), changed); !errors.Is(err, contracts.ErrIdempotencyConflict) {
				t.Fatalf("changed key: %v", err)
			}
			changed.IdempotencyKey = "different"
			if issue, err := restarted.ValidateWorkflowDraft(changed.ManifestYAML); err != nil || issue != nil {
				t.Fatalf("validation checked identity conflict: %+v %v", issue, err)
			}

			if _, err := restarted.Publish(t.Context(), changed); !errors.Is(err, ErrPublicationConflict) {
				t.Fatalf("changed identity: %v", err)
			}
			policy := validPolicyPublication(request.IdempotencyKey)
			if _, err := restarted.Publish(t.Context(), policy); !errors.Is(err, contracts.ErrIdempotencyConflict) {
				t.Fatalf("cross kind: %v", err)
			}
		})
	}
}

func TestWorkflowPublicationValidationCancellationAndAliases(t *testing.T) {
	manager := newTestManager(t, copyCoreFixture(t), filepath.Join(t.TempDir(), "managed"), ManagerOptions{})
	request := workflowPublication(t, "alias-copy")
	request.ManifestYAML = strings.Replace(request.ManifestYAML, "failed: {fail: {}}", "failed: &done {fail: {}}", 1)
	request.ManifestYAML = strings.Replace(request.ManifestYAML, "interrupted: {fail: {}}", "interrupted: *done", 1)
	if _, err := manager.Publish(t.Context(), request); err != nil {
		t.Fatal(err)
	}
	for _, replace := range [][2]string{{"kind: Workflow", "kind: AgentTemplate"}, {"version: \"1\"", "version: \"1\"\n  version: \"2\""}, {"spec:", "unknown: true\nspec:"}, {"artifact_builder@1", "missing@1"}, {"instructions/copy-planner.md", "instructions/missing.md"}, {"entryStage: copy", "entryStage: missing"}, {"kind: Workflow", "kind: Workflow\n---"}} {
		invalid := workflowPublication(t, "invalid-copy")
		invalid.ManifestYAML = strings.Replace(invalid.ManifestYAML, replace[0], replace[1], 1)
		if _, err := manager.Publish(t.Context(), invalid); !errors.Is(err, ErrInvalidPublication) {
			t.Fatalf("%v: %v", replace, err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	before := manager.Snapshot()
	if _, err := manager.Publish(ctx, workflowPublication(t, "cancelled")); !errors.Is(err, context.Canceled) || manager.Snapshot() != before {
		t.Fatalf("cancellation: %v", err)
	}
}

func TestWorkflowPublicationCapacityAndContainingCatalog(t *testing.T) {
	root, managed := copyCoreFixture(t), filepath.Join(t.TempDir(), "managed")
	original := workflowPublication(t, "operator-copy").ManifestYAML
	for i := range 1000 {
		writeFile(t, filepath.Join(root, "workflows", fmt.Sprintf("extra-%04d.yaml", i)), []byte(strings.Replace(original, "name: operator-copy", fmt.Sprintf("name: operator-%04d", i), 1)))
	}
	manager := newTestManager(t, root, managed, ManagerOptions{})
	// Populate fixture files once, exercising the same startup capacity rule without
	// 256 redundant whole-catalog reloads in a scale test.
	for i := range maxManagedWorkflows - 1 {
		writeFile(t, filepath.Join(managed, "workflows", fmt.Sprintf("managed-%04d.yaml", i)), []byte(strings.Replace(original, "name: operator-copy", fmt.Sprintf("name: managed-%04d", i), 1)))
	}
	manager = newTestManager(t, root, managed, ManagerOptions{})
	if _, err := manager.Publish(t.Context(), workflowPublication(t, "managed-last")); err != nil {
		t.Fatal(err)
	}
	if issue, err := manager.ValidateWorkflowDraft(workflowPublication(t, "overflow").ManifestYAML); err != nil || issue != nil {
		t.Fatalf("validation checked publication capacity: %+v %v", issue, err)
	}
	if _, err := manager.Publish(t.Context(), workflowPublication(t, "overflow")); !errors.Is(err, ErrInvalidPublication) {
		t.Fatalf("capacity: %v", err)
	}
	replay := workflowPublication(t, "managed-0000")
	if result, err := manager.Publish(t.Context(), replay); err != nil || !result.Replayed {
		t.Fatalf("capacity replay: %v", err)
	}
	t.Logf("catalog: %d Workflows, managed count %d", manager.Snapshot().Counts().Workflows, maxManagedWorkflows)
	// Independently exercise the encoded-byte ceiling with fewer than 256 versions.
	workflows := map[string]resolved.ResolvedWorkflow{}
	sources := map[string]ConfigurationSource{}
	base, _ := manager.Workflow("managed-0000@1")
	for i := range 65 {
		w := base.Clone()
		w.Ref.Name = fmt.Sprintf("bytes-%d", i)
		stage := w.Stages["copy"]
		stage.Objective = strings.Repeat("x", 1<<20)
		w.Stages["copy"] = stage
		key := fmt.Sprintf("bytes-%d@1", i)
		workflows[key] = w
		sources[configurationSourceKey(configurationWorkflows, key)] = ConfigurationSourceManaged
	}
	s := &Snapshot{workflows: workflows, sources: sources}
	last := workflows["bytes-64@1"]
	delete(workflows, "bytes-64@1")
	delete(workflows, "bytes-63@1")
	if err := s.validateManagedWorkflows(); err != nil {
		t.Fatalf("below byte limit: %v", err)
	}
	workflows["bytes-64@1"] = last
	workflows["bytes-63@1"] = last
	if err := s.validateManagedWorkflows(); !errors.Is(err, ErrInvalidPublication) {
		t.Fatalf("byte capacity: %v", err)
	}
}

func TestWorkflowPublicationConcurrentReadersAndDrift(t *testing.T) {
	root := copyCoreFixture(t)
	manager := newTestManager(t, root, filepath.Join(t.TempDir(), "managed"), ManagerOptions{})
	request := workflowPublication(t, "concurrent-copy")
	var group sync.WaitGroup
	for range 8 {
		group.Go(func() {
			if _, err := manager.Publish(t.Context(), request); err != nil {
				t.Error(err)
			}
		})
	}
	group.Wait()
	if _, err := manager.Snapshot().WorkflowDiscovery(); err != nil {
		t.Fatal(err)
	}
	if issue, err := manager.ValidateWorkflowDraft(workflowPublication(t, "refused").ManifestYAML); err != nil || issue != nil {
		t.Fatalf("before drift: %+v %v", issue, err)
	}
	writeFile(t, filepath.Join(root, "workflows", "drift.yaml"), []byte(workflowPublication(t, "drift").ManifestYAML))
	if _, err := manager.Publish(t.Context(), workflowPublication(t, "refused")); !errors.Is(err, ErrConfigurationDrift) {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(filepath.Join(manager.managedRoot, "workflows"))
	if err != nil || len(entries) != 1 {
		t.Fatalf("partial files %v %v", entries, err)
	}
}

func TestWorkflowPublicationChecksCandidateBeforeDurableWrite(t *testing.T) {
	root := copyCoreFixture(t)
	baseline := mustLoad(t, root).Counts().Workflows
	manager := newTestManager(t, root, filepath.Join(t.TempDir(), "managed"), ManagerOptions{OperatorRootChecks: []OperatorRootCheck{{
		Subject: "candidate policy", Check: func(string) error { return nil }, AfterLoad: func(snapshot *Snapshot) error {
			if snapshot.Counts().Workflows > baseline {
				return errors.New("candidate rejected")
			}
			return nil
		},
	}}})
	before := manager.Snapshot()
	if _, err := manager.Publish(t.Context(), workflowPublication(t, "rejected")); !errors.Is(err, ErrInvalidPublication) {
		t.Fatalf("candidate check: %v", err)
	}
	entries, err := os.ReadDir(filepath.Join(manager.managedRoot, "workflows"))
	if err != nil || len(entries) != 0 || manager.Snapshot() != before {
		t.Fatal("rejected candidate was published")
	}
}

func TestWorkflowPublicationPreservesAbsentContinuationThen(t *testing.T) {
	root, path := summaryWorkflowFixture(t)
	source := PublicationRequest{Kind: configurationWorkflows, IdempotencyKey: "continuation-copy", ManifestYAML: strings.Replace(string(readFile(t, path)), "name: artifact-copy", "name: continuation-copy", 1)}
	manager := newTestManager(t, root, filepath.Join(t.TempDir(), "managed"), ManagerOptions{})
	if _, err := manager.Publish(t.Context(), source); err != nil {
		t.Fatal(err)
	}
	restarted := newTestManager(t, root, manager.managedRoot, ManagerOptions{})
	if !snapshotsEqual(manager.Snapshot(), restarted.Snapshot()) {
		t.Fatal("presence changed on restart")
	}
	encoded := string(readFile(t, filepath.Join(manager.managedRoot, "workflows/continuation-copy@1.yaml")))
	if strings.Contains(encoded, "then:") {
		t.Fatal("persisted absent then")
	}
}

func TestWorkflowPublicationValidationMessageBounds(t *testing.T) {
	for _, reason := range []string{"missing reference", strings.Repeat("x", 490) + "я", strings.Repeat("я", 400), strings.Repeat("😀", 200), string([]byte{0xff})} {
		err := invalidWorkflowPublication(errors.New(reason))
		classified, ok := apierror.Of(err)
		if !ok || !errors.Is(err, ErrInvalidPublication) || classified.ErrorKind() != apierror.InvalidRequest {
			t.Fatalf("classification lost: %v", err)
		}
		message := apierror.MessageOf(classified)
		if len(message) == 0 || len(message) > 512 || !utf8.ValidString(message) {
			t.Fatalf("invalid message: %q", message)
		}
		if len("Workflow validation: "+reason) > 512 && !strings.HasSuffix(message, "...") {
			t.Fatal("truncation is not visible")
		}
	}
}

func TestSharedPublicationBranchBindings(t *testing.T) {
	var fixture struct{ Workflow string }
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-publication.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	const ref = "paired-publication@1"
	load := func(doc string) resolved.ResolvedWorkflow {
		t.Helper()
		root := copyCoreFixture(t)
		if err := os.WriteFile(filepath.Join(root, "workflows", "paired.yaml"), []byte(doc), 0600); err != nil {
			t.Fatal(err)
		}
		workflow, err := mustLoad(t, root).ResolveRunWorkflow(t.Context(), ref, nil)
		if err != nil {
			t.Fatal(err)
		}
		return workflow
	}
	ordinary := load(fixture.Workflow)
	if err := configloadtest.CheckPublicationBranches(ordinary); err != nil {
		t.Fatal(err)
	}
	prepare := ordinary.Stages[ordinary.EntryStage]
	if prepare.On.Succeeded.NextStage != "publish" || prepare.On.Failed.NextStage != "publish-partial" {
		t.Fatal("publication paths not reachable")
	}
	manager := newTestManager(t, copyCoreFixture(t), filepath.Join(t.TempDir(), "managed"), ManagerOptions{})
	request := PublicationRequest{Kind: configurationWorkflows, ManifestYAML: fixture.Workflow, IdempotencyKey: "paired-publication"}
	if issue, err := manager.ValidateWorkflowDraft(request.ManifestYAML); err != nil || issue != nil {
		t.Fatal(issue, err)
	}
	if _, err := manager.Publish(t.Context(), request); err != nil {
		t.Fatal(err)
	}
	published, err := manager.Snapshot().ResolveRunWorkflow(t.Context(), ref, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := configloadtest.CheckPublicationBranches(published); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(ordinary.Stages, published.Stages) {
		t.Fatal("managed publication changed resolved branches")
	}
	// This alternative is structurally valid but silently changes the evidence
	// selected by one branch. Exercise the check independently of schema validation.
	before, after, ok := strings.Cut(fixture.Workflow, "    publish-partial:")
	if !ok {
		t.Fatal("missing partial path")
	}
	drift := before + "    publish-partial:" + strings.Replace(after, "name: evidence,", "name: candidates,", 1)
	if configloadtest.CheckPublicationBranches(load(drift)) == nil {
		t.Fatal("undetected publication drift")
	}
}
