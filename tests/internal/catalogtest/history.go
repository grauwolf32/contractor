// Package catalogtest stages exact historical releases for regression tests.
// Only test binaries import it. Production catalog loading has no history path.
package catalogtest

import (
	"embed"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"go.yaml.in/yaml/v4"
)

//go:embed testdata/workflows/*.yaml testdata/audit-profiles/*.yaml
var retired embed.FS

// AddHistory restores the retained manifests to a private fixture root.
// CopyFS rejects collisions so a fixture can never replace a current manifest.
func AddHistory(t testing.TB, staged string) {
	t.Helper()
	history, err := fs.Sub(retired, "testdata")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(staged, history); err != nil {
		t.Fatalf("stage historical catalog: %v", err)
	}
}

// WithHistory copies the supplied catalog, including its original digest lock.
// Callers resolve the resulting union using the ordinary configuration loader.
func WithHistory(t testing.TB, source string) string {
	t.Helper()
	root := filepath.Join(t.TempDir(), "configs")
	if err := os.CopyFS(root, os.DirFS(source)); err != nil {
		t.Fatal(err)
	}
	AddHistory(t, root)
	return root
}

// AddProjectOpenAPI adds the four-stage test builder under its own version.
// The locked @1 manifest is still available for exact historical replays.
func AddProjectOpenAPI(t testing.TB, staged string) {
	t.Helper()
	raw, err := retired.ReadFile("testdata/workflows/openapi_from_workspace.yaml")
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	doc["metadata"].(map[string]any)["version"] = "1.1"
	outputs := doc["spec"].(map[string]any)["outputs"].(map[string]any)
	for _, name := range []string{"openapi", "openapi_validation_report"} {
		outputs[name].(map[string]any)["projectMaterial"] = true
	}
	data, err := yaml.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(filepath.Join(staged, "workflows", "project_openapi_fixture.yaml"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.Write(data); err != nil {
		t.Fatal(err)
	}
}
