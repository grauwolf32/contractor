package e2e

import (
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

// Resolve both selections with the same committed lock. A reused identity,
// missing dependency or changed historical closure must fail the real loader.
func TestRetiredCatalogVersionsAreFixtureOnly(t *testing.T) {
	const root = "../../configs"
	managed := filepath.Join(t.TempDir(), "empty")
	current, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	full, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, root), managed)
	if err != nil {
		t.Fatal(err)
	}
	workflows, profiles := current.Workflows(), current.AuditProfiles()
	if n := len(full.Workflows()) - len(workflows); n != 65 {
		t.Fatalf("historical Workflow count = %d, want 65", n)
	}
	if n := len(full.AuditProfiles()) - len(profiles); n != 41 {
		t.Fatalf("historical AuditProfile count = %d, want 41", n)
	}
	// Every family still has a shipped entry. The 12 older Workflow selections
	// are deliberate exceptions to taking the largest published version.
	names := map[string]bool{}
	for _, w := range workflows {
		names[w.Ref.Name] = true
	}
	for _, w := range full.Workflows() {
		if !names[w.Ref.Name] {
			t.Errorf("removed entire Workflow family %q", w.Ref.Name)
		}
	}
	names = map[string]bool{}
	for _, p := range profiles {
		names[p.Ref.Name] = true
	}
	for _, p := range full.AuditProfiles() {
		if !names[p.Ref.Name] {
			t.Errorf("removed entire AuditProfile family %q", p.Ref.Name)
		}
	}
	for _, ref := range []string{
		"audit-hypothesis-generation@1", "audit-openapi-nuclei-scan@1",
		"audit-hypothesis-source-generation@2", "audit-hypothesis-source-generation@3",
		"audit-source-check@4", "audit-source-check@5", "audit-source-check@9", "source-openapi-prepare-work@2",
		"source-findings-review@1", "document-merge@1", "likec4-from-workspace@5", "openapi-from-workspace@5",
	} {
		if _, err := current.Workflow(ref); err != nil {
			t.Errorf("missing required Workflow %s: %v", ref, err)
		}
	}
	if _, err := current.Workflow("openapi-from-workspace@1"); err == nil {
		t.Error("removed Workflow still selectable")
	}
	if _, err := current.AuditProfile("source-checklist@3"); err == nil {
		t.Error("removed profile still selectable")
	}
}
