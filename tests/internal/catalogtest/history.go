// Package catalogtest stages exact historical releases for regression tests.
// Only test binaries import it. Production catalog loading has no history path.
package catalogtest

import (
	"embed"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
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
