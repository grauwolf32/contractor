package contextcompaction

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
)

func TestValidationPilotResolvesRealDomainToolsAndNoneBaseline(t *testing.T) {
	_, source, _, _ := runtime.Caller(0)
	root := filepath.Clean(filepath.Join(filepath.Dir(source), "../../.."))
	catalog := t.TempDir()
	if err := os.CopyFS(catalog, os.DirFS(filepath.Join(root, "configs"))); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(catalog, os.DirFS(filepath.Join(filepath.Dir(source), "validation_pilot/catalog"))); err != nil {
		t.Fatal(err)
	}
	managed := filepath.Join(t.TempDir(), "managed")
	if _, err := configload.UpdateCatalogLock(catalog, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(catalog, managed)
	if err != nil {
		t.Fatal(err)
	}
	for _, arm := range []string{"none", "repair"} {
		workflow, err := snapshot.Workflow("validation-pilot-" + arm + "@1")
		if err != nil {
			t.Fatal(err)
		}
		build := workflow.Stages["openapi_build"]
		worker := build.Agents["builder"]
		if worker.ContextManagement.IsCompact() || worker.Template.Summarizer != nil {
			t.Fatal("baseline builder must keep full context without summary/compaction")
		}
		if arm == "none" && len(workflow.Stages) != 1 || arm == "repair" && len(workflow.Stages) != 2 {
			t.Fatal("unexpected pilot Stage composition")
		}
	}
}
