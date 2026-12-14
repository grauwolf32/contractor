package e2e

import (
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configload/configloadtest"
)

func TestCatalogPublicationBranchBindings(t *testing.T) {
	catalog, _, err := configload.LoadUnionReadOnly("../../configs", filepath.Join(t.TempDir(), "empty"))
	if err != nil {
		t.Fatal(err)
	}
	pairs := 0
	families := map[string]bool{}
	for _, workflow := range catalog.Workflows() {
		if _, ok := workflow.Stages["publish-partial"]; !ok {
			continue
		}
		pairs++
		families[workflow.Ref.Name] = true
		if err := configloadtest.CheckPublicationBranches(workflow); err != nil {
			t.Errorf("%s@%s: %v", workflow.Ref.Name, workflow.Ref.Version, err)
		}
	}
	// Check future versions too, while guarding against an empty selection.
	if pairs < 8 || len(families) < 7 {
		t.Fatalf("checked only %d pairs across %d families", pairs, len(families))
	}
}
