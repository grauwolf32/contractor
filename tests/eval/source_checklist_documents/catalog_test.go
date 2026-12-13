package sourcechecklistdocuments_test

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func TestExactDocumentsPreserveSourceChecklistBudgets(t *testing.T) {
	_, source, _, _ := runtime.Caller(0)
	repo := filepath.Clean(filepath.Join(filepath.Dir(source), "../../.."))
	root := filepath.Join(t.TempDir(), "configs")
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs"))); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs/evals/source-checklist-documents"))); err != nil {
		t.Fatal(err)
	}
	managed := filepath.Join(t.TempDir(), "managed")
	catalogtest.AddHistory(t, root)
	if _, err := configload.UpdateCatalogLock(root, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	before, err := snapshot.ResolveAuditProfile(context.Background(), "source-checklist@4")
	if err != nil {
		t.Fatal(err)
	}
	after, err := snapshot.ResolveAuditProfile(context.Background(), "source-checklist@5")
	if err != nil {
		t.Fatal(err)
	}
	control, err := snapshot.ResolveAuditProfile(context.Background(), "eval-source-checklist-control@1")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(before.Workflows, control.Workflows) {
		t.Fatal("study control changed the original checking closure")
	}
	normalized := control.Program
	delete(normalized.Inputs, "material")
	delete(normalized.Inputs, "materials")
	if !reflect.DeepEqual(before.Program, normalized) {
		t.Fatal("study control changed original program behavior")
	}
	for _, slot := range []string{"material", "materials"} {
		contract, ok := after.Program.Inputs[slot]
		if !ok || contract.Required {
			t.Fatalf("%s must be optional", slot)
		}
		mapping := after.Program.Workflows["check"].Inputs[slot]
		if mapping.Source != "audit-input" || mapping.Name != slot {
			t.Fatalf("%s is not explicitly forwarded", slot)
		}
	}
	if !reflect.DeepEqual(before.Program.Limits, after.Program.Limits) || !reflect.DeepEqual(before.Program.Policy, after.Program.Policy) || !reflect.DeepEqual(before.Program.SeedSource, after.Program.SeedSource) {
		t.Fatal("profile budget, policy or fixed seed drift")
	}
	oldWorker := before.Workflows["check"].Stages["check"].ExecutionConfig.Agents["checker"]
	newWorker := after.Workflows["check"].Stages["check"].ExecutionConfig.Agents["checker"]
	if !reflect.DeepEqual(oldWorker, newWorker) || newWorker.ModelPolicy.MaxOutputTokens != 4096 {
		t.Fatal("effective worker budget/model drift")
	}
	workflow := after.Workflows["check"]
	if workflow.Ref.Version != "6" || workflow.Stages["check"].Agents["checker"].Template.Ref.Version != "5" {
		t.Fatal("document-aware caller identity drift")
	}
	if !workflow.Inputs["materials"].MaterialSet {
		t.Fatal("documents bypass common exact material-set preparation")
	}
	for _, slot := range []string{"material", "materials"} {
		c := workflow.Stages["check"].Context.Artifacts[slot]
		if c.Required || c.Namespace != "inputs" || c.Name != slot {
			t.Fatalf("wrong optional Stage context: %+v", c)
		}
	}
	raw, err := os.ReadFile(filepath.Join(filepath.Dir(source), "testdata/predecessors.json"))
	if err != nil {
		t.Fatal(err)
	}
	var pins map[string]string
	if err = json.Unmarshal(raw, &pins); err != nil {
		t.Fatal(err)
	}
	for p, want := range pins {
		raw, err = os.ReadFile(filepath.Join(filepath.Dir(root), p))
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprintf("%x", sha256.Sum256(raw)) != want {
			t.Fatalf("published predecessor changed: %s", p)
		}
	}
}

func TestQwen32KChecklistComparisonKeepsMatchedBudgets(t *testing.T) {
	_, source, _, _ := runtime.Caller(0)
	repo := filepath.Clean(filepath.Join(filepath.Dir(source), "../../.."))
	root, managed := filepath.Join(t.TempDir(), "configs"), filepath.Join(t.TempDir(), "managed")
	for _, from := range []string{"configs", "configs/evals/source-checklist-documents"} {
		if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, from))); err != nil {
			t.Fatal(err)
		}
	}
	catalogtest.AddHistory(t, root)
	if _, err := configload.UpdateCatalogLock(root, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	control, err := snapshot.ResolveAuditProfile(context.Background(), "eval-source-checklist-control@2")
	if err != nil {
		t.Fatal(err)
	}
	candidate, err := snapshot.ResolveAuditProfile(context.Background(), "source-checklist@6")
	if err != nil {
		t.Fatal(err)
	}
	old, err := snapshot.ResolveAuditProfile(context.Background(), "source-checklist@5")
	if err != nil {
		t.Fatal(err)
	}
	a := control.Workflows["check"].Stages["check"].ExecutionConfig.Agents["checker"]
	b := candidate.Workflows["check"].Stages["check"].ExecutionConfig.Agents["checker"]
	if !reflect.DeepEqual(a, b) {
		t.Fatal("Qwen comparison execution selections differ")
	}
	policy := b.ModelPolicy
	if policy.Ref.PolicyID != "source_checklist_qwen4_32k" || policy.Ref.Version != "1" || policy.Model != "lm_studio/qwen4-35b-a3b-abliterated@5b575331d2f5ddf4/audit-completion-model" || policy.MaxOutputTokens != 32768 || policy.ContextWindowTokens != 262144 {
		t.Fatalf("wrong model/capacity: %+v", policy)
	}
	previous := old.Workflows["check"].Stages["check"].ExecutionConfig.Agents["checker"].ModelPolicy
	if policy.MaxModelCalls != previous.MaxModelCalls || policy.MaxToolCalls != previous.MaxToolCalls || policy.MaxTotalTokens != previous.MaxTotalTokens || !reflect.DeepEqual(policy.Temperature, previous.Temperature) {
		t.Fatal("non-output invocation budgets changed")
	}
	if !reflect.DeepEqual(control.Program.Limits, candidate.Program.Limits) || !reflect.DeepEqual(old.Program.Limits, candidate.Program.Limits) || !reflect.DeepEqual(old.Program.Policy, candidate.Program.Policy) || !reflect.DeepEqual(control.Program.SeedSource, candidate.Program.SeedSource) {
		t.Fatal("comparison limits, policy or seed changed")
	}
	if control.Workflows["check"].Stages["check"].Agents["checker"].Template.Ref.Version != "4" || candidate.Workflows["check"].Stages["check"].Agents["checker"].Template.Ref.Version != "5" {
		t.Fatal("comparison changed the instruction/template variants")
	}
	for _, slot := range []string{"material", "materials"} {
		if _, present := control.Program.Workflows["check"].Inputs[slot]; present {
			t.Fatal("control forwards a document")
		}
		if !reflect.DeepEqual(old.Program.Workflows["check"].Inputs[slot], candidate.Program.Workflows["check"].Inputs[slot]) {
			t.Fatal("candidate changed exact document mapping")
		}
	}
	if !candidate.Workflows["check"].Inputs["materials"].MaterialSet {
		t.Fatal("candidate bypasses common material-set preparation")
	}
}
