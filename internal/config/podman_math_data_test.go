package config

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
)

// The Linux replay uses the same Workflow and operator pins as this catalog test.
func TestPodmanMathDataStage(t *testing.T) {
	root := t.TempDir()
	fixtures := "../../runtime/tests/fixtures"
	for _, dir := range []string{"testdata/valid", fixtures + "/math-data/operator"} {
		if err := os.CopyFS(root, os.DirFS(dir)); err != nil {
			t.Fatal(err)
		}
	}
	policy := readFile(t, fixtures+"/podman-python-check/model-policies/worker.yaml")
	if err := os.WriteFile(filepath.Join(root, "model-policies", "worker_v2.yaml"), policy, 0600); err != nil {
		t.Fatal(err)
	}
	snapshot, err := LoadUnionReadOnly(root, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	w, err := snapshot.Workflow("math-check@1")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := resolved.EncodeResolvedWorkflowSnapshot(w)
	if err != nil {
		t.Fatal(err)
	}
	replay, err := resolved.DecodeResolvedWorkflowSnapshot(raw)
	if err != nil {
		t.Fatal(err)
	}
	got := replay.Stages["check"].SandboxEnvironment
	if got.Ref != "math@2" || got.AMD64 == "" || got.ARM64 != "" ||
		got != snapshot.environments["math@2"] || got.AMD64 == snapshot.environments["math@1"].AMD64 {
		t.Fatalf("unexpected environment %v", got)
	}
}
