package public

import (
	"bytes"
	"encoding/json"
	"fmt"
	"github.com/grauwolf32/contractor/internal/configtest"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/configload"
)

func TestPublicWorkflowPublicationValidationMessages(t *testing.T) {
	router, err := gorillamux.NewRouter(loadPublicOpenAPI(t))
	if err != nil {
		t.Fatal(err)
	}
	source, err := os.ReadFile("testdata/catalog/workflows/artifact_copy_v2_memory.yaml")
	if err != nil {
		t.Fatal(err)
	}
	manifest := strings.Replace(string(source), "name: artifact-copy", "name: validation-copy", 1)
	publish := func(handler http.Handler, source string) *httptest.ResponseRecorder {
		body, _ := json.Marshal(map[string]string{"manifestYaml": source})
		request := newPublicContractRequest(http.MethodPost, "/v1/workflows", body)
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set(idempotencyKeyHeader, "validate-draft")
		return serveAndValidatePublicContract(t, router, handler, request, false)
	}
	message := func(response *httptest.ResponseRecorder, status int, code string) string {
		t.Helper()
		assertErrorEnvelope(t, response, status, code, false)
		var envelope struct {
			Message string `json:"message"`
		}
		if err := json.Unmarshal(response.Body.Bytes(), &envelope); err != nil {
			t.Fatal(err)
		}
		if !utf8.ValidString(envelope.Message) || len(envelope.Message) > 512 {
			t.Fatalf("unbounded/invalid message: %q", envelope.Message)
		}
		return envelope.Message
	}
	t.Run("authored validation", func(t *testing.T) {
		fixture := newHandlerFixtureWithConfig(t, publicCatalogFixture)
		before := fixture.configs.Snapshot()
		for _, test := range []struct{ name, source, want string }{
			{"YAML", "kind: [", "manifestYaml"},
			{"envelope", strings.Replace(manifest, "kind: Workflow", "kind: AgentTemplate", 1), "kind"},
			{"unknown field", strings.Replace(manifest, "spec:", "unknownField: true\nspec:", 1), "unknownField"},
			{"template", strings.Replace(manifest, "artifact_builder@2", "missing-builder@1", 1), "missing-builder@1"},
			{"instruction", strings.Replace(manifest, "instructions/copy-planner.md", "instructions/missing.md", 1), "instructions/missing.md"},
			{"graph", strings.Replace(manifest, "entryStage: copy", "entryStage: missing", 1), "entryStage"},
			{"policy", strings.Replace(manifest, "modelPolicy: worker@2", "modelPolicy: missing-policy@1", 1), "missing-policy@1"},
			{"Unicode bound", strings.Replace(manifest, "spec:", strings.Repeat("я", 400)+": true\nspec:", 1), "manifestYaml"},
		} {
			t.Run(test.name, func(t *testing.T) {
				got := message(publish(fixture.handler, test.source), 400, "invalid_request")
				if !strings.Contains(got, test.want) {
					t.Fatalf("validation reason missing %q: %s", test.want, got)
				}
				if fixture.configs.Snapshot() != before {
					t.Fatal("rejected publication changed snapshot")
				}
			})
		}
		if response := publish(fixture.handler, manifest); response.Code != 201 {
			t.Fatalf("corrected draft could not publish: %s", response.Body)
		}
	})
	t.Run("managed capacity", func(t *testing.T) {
		managed := filepath.Join(t.TempDir(), "managed")
		if err := os.MkdirAll(filepath.Join(managed, "workflows"), 0700); err != nil {
			t.Fatal(err)
		}
		for i := range 256 {
			name := fmt.Sprintf("capacity-%03d", i)
			data := strings.Replace(string(source), "name: artifact-copy", "name: "+name, 1)
			if err := os.WriteFile(filepath.Join(managed, "workflows", name+"@2.yaml"), []byte(data), 0600); err != nil {
				t.Fatal(err)
			}
		}
		manager, _, err := configload.NewManager(config.ManagerOptions{OperatorRoot: publicCatalogFixture, ManagedRoot: managed, PublicationKeys: &configtest.PublicationKeys{}})
		if err != nil {
			t.Fatal(err)
		}
		fixture := newHandlerFixtureWithAuth(t, publicCatalogFixture, newTestAuthentication(t), mustTestOrigins(t), false, nil, func(services *testServices) {
			services.Config = manager
			services.ConfigurationPublisher = manager
		})
		before := manager.Snapshot()
		got := message(publish(fixture.handler, manifest), 400, "invalid_request")
		if !strings.Contains(got, "capacity") || !strings.Contains(got, "256") {
			t.Fatalf("capacity reason missing: %s", got)
		}
		entries, err := os.ReadDir(filepath.Join(managed, "workflows"))
		if err != nil || len(entries) != 256 || manager.Snapshot() != before {
			t.Fatal("capacity rejection mutated catalog")
		}
	})
	t.Run("filesystem cause stays private", func(t *testing.T) {
		managed := filepath.Join(t.TempDir(), "private-managed-root")
		manager, _, err := configload.NewManager(config.ManagerOptions{OperatorRoot: publicCatalogFixture, ManagedRoot: managed, PublicationKeys: &configtest.PublicationKeys{}})
		if err != nil {
			t.Fatal(err)
		}
		fixture := newHandlerFixtureWithAuth(t, publicCatalogFixture, newTestAuthentication(t), mustTestOrigins(t), false, nil, func(services *testServices) { services.Config = manager; services.ConfigurationPublisher = manager })
		directory := filepath.Join(managed, "workflows")
		if err := os.Chmod(directory, 0500); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := os.Chmod(directory, 0700); err != nil {
				t.Error(err)
			}
		})
		response := publish(fixture.handler, manifest)
		assertErrorEnvelope(t, response, 500, "internal_error", true)
		if bytes.Contains(response.Body.Bytes(), []byte(managed)) || bytes.Contains(response.Body.Bytes(), []byte("permission denied")) {
			t.Fatalf("filesystem cause disclosed: %s", response.Body)
		}
	})
	t.Run("internal reload cause stays private", func(t *testing.T) {
		operator := filepath.Join(t.TempDir(), "private-operator-root")
		if err := os.CopyFS(operator, os.DirFS(publicCatalogFixture)); err != nil {
			t.Fatal(err)
		}
		fixture := newHandlerFixtureWithConfig(t, operator)
		if err := os.WriteFile(filepath.Join(operator, "workflows", "broken.yaml"), []byte("PRIVATE_RELOAD_CAUSE: ["), 0600); err != nil {
			t.Fatal(err)
		}
		response := publish(fixture.handler, manifest)
		_ = message(response, 409, "configuration_drift")
		for _, private := range []string{operator, "PRIVATE_RELOAD_CAUSE", "broken.yaml"} {
			if bytes.Contains(response.Body.Bytes(), []byte(private)) {
				t.Fatalf("internal cause disclosed: %s", response.Body)
			}
		}
	})
}
