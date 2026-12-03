package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedDocumentResponsePolicyAuthoring(t *testing.T) {
	var cases []struct {
		Mode, Runtime, Ref string
		Tools              []string
		Valid              bool
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "document-response-policy.json"), &cases); err != nil {
		t.Fatal(err)
	}
	for i, c := range cases {
		t.Run(fmt.Sprintf("%d-%s", i, c.Ref), func(t *testing.T) {
			root := copyCoreFixture(t)
			text := fmt.Sprintf(`apiVersion: contractor/v1alpha1
kind: AgentTemplate
metadata: {name: artifact_builder, version: "1"}
spec:
  description: Test document recovery selection
  runtime: %s@1
  responseRecovery: %s
  instructions: {ref: instructions/artifact-builder.md}
  toolsets:
    - ref: %s
      tools: [%s]
  sandboxProfile: local-workdir@1
`, c.Runtime, c.Mode, c.Ref, strings.Join(c.Tools, ", "))
			writeFile(t, filepath.Join(root, "agent-templates/artifact_builder.yaml"), []byte(text))
			_, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if (err == nil) != c.Valid {
				t.Fatalf("selection %+v: %v", c, err)
			}
		})
	}
}

func TestDocumentResponseRecoveryAuthoring(t *testing.T) {
	for _, value := range []string{"document@1", "unknown", "null", "''"} {
		t.Run(value, func(t *testing.T) {
			root := copyCoreFixture(t)
			// The ordinary artifact fixture has document tools only after this explicit
			// selection. Other tests continue to exercise its original tool authority.
			path := filepath.Join(root, "agent-templates/artifact_builder.yaml")
			content, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			text := strings.Replace(string(content), "  runtime: adk@1", "  runtime: adk@1\n  responseRecovery: "+value, 1)
			if err := os.WriteFile(path, []byte(text), 0600); err != nil {
				t.Fatal(err)
			}
			// The fixture has filesystem tools, so even document@1 must be rejected.
			if _, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")); err == nil {
				t.Fatal("invalid response recovery selection admitted")
			}
		})
	}
}
