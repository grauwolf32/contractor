//go:build e2e

package e2e

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
	"go.yaml.in/yaml/v4"
)

// Reuses the ordinary process harness: no second Server or catalog service.
func publishProcessWorkflow(t *testing.T, ctx context.Context, client *http.Client, baseURL, root, name string, replay bool, source []byte) []byte {
	t.Helper()
	if source == nil {
		raw, err := os.ReadFile(filepath.Join(root, "workflows", "likec4_from_workspace.yaml"))
		if err != nil {
			t.Fatal(err)
		}
		var document map[string]any
		if err := yaml.Unmarshal(raw, &document); err != nil {
			t.Fatal(err)
		}
		document["metadata"].(map[string]any)["name"] = name
		outputs := document["spec"].(map[string]any)["outputs"].(map[string]any)
		for _, slot := range []string{"likec4", "likec4_validation_report"} {
			outputs[slot].(map[string]any)["projectMaterial"] = true
		}
		source, err = yaml.Marshal(document)
		if err != nil {
			t.Fatal(err)
		}
	}
	body, err := json.Marshal(map[string]string{"manifestYaml": string(source)})
	if err != nil {
		t.Fatal(err)
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/v1/workflows", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Authorization", "Bearer "+publicToken)
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Idempotency-Key", "publish-"+name)
	response := do(t, client, request, http.StatusCreated)
	defer response.Body.Close()
	if (response.Header.Get("Idempotency-Replayed") == "true") != replay {
		t.Fatalf("replay header: %v", response.Header)
	}
	var resource publicapi.WorkflowResource
	decodeResponse(t, response, &resource)
	if resource.Ref.Name != name || resource.Ref.Version != "1" {
		t.Fatalf("publication: %+v", resource)
	}
	return source
}
