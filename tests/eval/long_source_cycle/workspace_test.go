package longsourcecycle_test

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

// Only test-local @2 profiles and generators use the current workspace
// contract. The original @1 inputs remain frozen for the recorded studies.
func currentStudyCatalog(t *testing.T) *config.Snapshot {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	source := filepath.Join(filepath.Dir(file), "../../../configs")
	root := catalogtest.WithHistory(t, source)
	managed := filepath.Join(t.TempDir(), "managed")
	for _, study := range []struct{ folder, prefix string }{
		{"long-source-cycle", "eval-long-source-"},
		{"long-source-cycle-budget32k", "eval-long-source32k-"},
		{"long-source-summary24-repair", "eval-long-source24r-"},
	} {
		if err := os.CopyFS(root, os.DirFS(filepath.Join(source, "evals", study.folder))); err != nil {
			t.Fatal(err)
		}
		for _, arm := range []string{"control", "candidate"} {
			name := study.prefix + arm
			generator := name + "-generate"
			stageVersionTwo(t, filepath.Join(root, "workflows", generator+".yaml"),
				"      context:\n        artifacts:", contextWithWorkspace)
			for _, suffix := range []string{"", "-smoke"} {
				stageVersionTwo(t, filepath.Join(root, "audit-profiles", name+suffix+".yaml"),
					"ref: "+generator+"@1", "ref: "+generator+"@2")
			}
		}
	}
	if _, err := configload.UpdateCatalogLock(root, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	return snapshot
}

const contextWithWorkspace = `      context:
        workspace:
          mode: overlay
          sources:
            - artifact: source
              target: ''
        artifacts:`

// Apply exactly two edits to each private copy before locking. Refuse an
// unexpected source layout instead of silently publishing a different study.
func stageVersionTwo(t *testing.T, path, old, updated string) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	const version = "\n  version: '1'\n"
	text := string(raw)
	if strings.Count(text, version) != 1 || strings.Count(text, old) != 1 {
		t.Fatalf("unexpected frozen study input %s", path)
	}
	text = strings.Replace(text, version, "\n  version: '2'\n", 1)
	text = strings.Replace(text, old, updated, 1)
	if err := os.WriteFile(path, []byte(text), 0600); err != nil {
		t.Fatal(err)
	}
}
