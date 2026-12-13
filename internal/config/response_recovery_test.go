package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRemovedResponseRecoveryAuthoring(t *testing.T) {
	for _, value := range []string{"document@1", "unknown", "null", "''"} {
		t.Run(value, func(t *testing.T) {
			root := copyCoreFixture(t)
			path := filepath.Join(root, "agent-templates/artifact_builder.yaml")
			content, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")); err != nil {
				t.Fatal(err)
			}
			text := strings.Replace(string(content), "  runtime: adk@1", "  runtime: adk@1\n  responseRecovery: "+value, 1)
			if err := os.WriteFile(path, []byte(text), 0600); err != nil {
				t.Fatal(err)
			}
			if _, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")); err == nil {
				t.Fatal("invalid response recovery selection admitted")
			}
		})
	}
}
