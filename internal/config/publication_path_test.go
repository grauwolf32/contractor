package config

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
)

func TestManagedPublicationRejectsOperatorPathCollision(t *testing.T) {
	for _, test := range []struct {
		name, subtree, original, target string
		request                         PublicationRequest
	}{
		{"Workflow", "workflows", "artifact_copy.yaml", "published-copy@1.yaml", workflowPublication(t, "published-copy")},
		{"ModelPolicy", "model-policies", "worker.yaml", "ui-worker@2.yaml", validPolicyPublication("policy-path")},
		{"Gateway", "llm-gateways", "local_litellm.yaml", "published-gateway@1.yaml", PublicationRequest{
			Kind: ConfigurationLLMGateways, Name: "published-gateway", Version: "1", IdempotencyKey: "gateway-path",
			LLMGateway: &LLMGatewayPublication{Protocol: llmgateway.OpenAICompatibleProtocol, URL: "https://gateway.example.test/v1"},
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			root, managed := copyCoreFixture(t), filepath.Join(t.TempDir(), "managed")
			operatorPath := filepath.Join(root, test.subtree, test.target)
			if err := os.Rename(filepath.Join(root, test.subtree, test.original), operatorPath); err != nil {
				t.Fatal(err)
			}
			original := readFile(t, operatorPath)
			manager := newTestManager(t, root, managed, ManagerOptions{})
			before := manager.Snapshot()
			if _, err := manager.Publish(t.Context(), test.request); !errors.Is(err, ErrPublicationConflict) {
				t.Fatalf("operator path collision must reject before publication: %v", err)
			}
			entries, err := os.ReadDir(filepath.Join(managed, test.subtree))
			if err != nil || len(entries) != 0 || manager.Snapshot() != before {
				t.Fatalf("rejection mutated catalog: %v %v", entries, err)
			}
			if string(readFile(t, operatorPath)) != string(original) {
				t.Fatal("operator file changed")
			}
			restarted := newTestManager(t, root, managed, ManagerOptions{})
			if !snapshotsEqual(before, restarted.Snapshot()) {
				t.Fatal("restart changed catalog")
			}
			next := test.request
			next.IdempotencyKey += "-next"
			if next.Kind == configurationWorkflows {
				next.ManifestYAML = strings.Replace(next.ManifestYAML, "name: published-copy", "name: published-next", 1)
			} else {
				next.Name += "-next"
			}
			if _, err := manager.Publish(t.Context(), next); err != nil {
				t.Fatalf("next valid publication: %v", err)
			}
			restarted = newTestManager(t, root, managed, ManagerOptions{})
			if !snapshotsEqual(manager.Snapshot(), restarted.Snapshot()) {
				t.Fatal("successful publication differs after restart")
			}
		})
	}
}
