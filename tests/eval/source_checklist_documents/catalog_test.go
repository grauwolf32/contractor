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
)

func TestExactDocumentsPreserveSourceChecklistBudgets(t *testing.T) {
	_, source, _, _ := runtime.Caller(0)
	repo := filepath.Clean(filepath.Join(filepath.Dir(source), "../../.."))
	root := filepath.Join(t.TempDir(), "configs")
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs"))); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(filepath.Join(root, "audit-profiles"), os.DirFS(filepath.Join(repo, "configs/evals/source-checklist-documents/audit-profiles"))); err != nil {
		t.Fatal(err)
	}
	managed := filepath.Join(t.TempDir(), "managed")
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
		raw, err = os.ReadFile(filepath.Join(repo, p))
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprintf("%x", sha256.Sum256(raw)) != want {
			t.Fatalf("published predecessor changed: %s", p)
		}
	}
}
