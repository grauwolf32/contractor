package public

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
)

func TestMCPWorkflowProjectionIncludesLaterConsumersAndBoundsPreview(t *testing.T) {
	w := catalogWorkflow(t, "artifact-copy@2")
	nativeStage := w.Stages[w.EntryStage]
	// Retain the real resolved contract and replace only its selected tools.
	stage := w.Stages[w.EntryStage]
	for name, binding := range stage.Agents {
		binding.Template.Runtime = contracts.WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}
		binding.Template.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "mcp", Version: "1"}, Tools: []string{"docs-lookup"}}}
		stage.Agents = map[string]resolved.ResolvedAgentBinding{name: binding}
		break
	}
	w.Stages = map[string]resolved.ResolvedStage{}
	w.EntryStage = "initial"
	w.Stages["initial"] = nativeStage
	for i := range 33 {
		w.Stages[fmt.Sprintf("later-%02d", i)] = stage
	}
	view := workflowResourceReadModel(w)
	m := view.MCPRequirements
	if !m.Required || m.TotalConsumers != 33 || !m.Truncated || len(m.Consumers) != 32 || m.Consumers[0].Stage != "later-00" || m.Consumers[31].Stage != "later-31" || m.Consumers[0].Tools[0] != "docs-lookup" {
		t.Fatal("incorrect MCP requirement preview", m)
	}
	body, err := json.Marshal(view)
	if err != nil {
		t.Fatal(err)
	}
	var value any
	if err := json.Unmarshal(body, &value); err != nil {
		t.Fatal(err)
	}
	if err := loadPublicOpenAPI(t).Components.Schemas["WorkflowResource"].Value.VisitJSON(value); err != nil {
		t.Fatal("MCP Workflow contract", err)
	}
	native := workflowResourceReadModel(catalogWorkflow(t, "artifact-copy@2")).MCPRequirements
	if native.Required || native.TotalConsumers != 0 || native.Truncated || native.Consumers == nil {
		t.Fatal("native Workflow incorrectly requires MCP")
	}
}

func TestMCPLabelMutationReplayKeepsOriginalSafeSummary(t *testing.T) {
	f := newHandlerFixture(t)
	request := func(method, path, body, key, match, none string, status int) runtimeLabelResponse {
		w := httptest.NewRecorder()
		r := runtimeMutationRequest(t, method, path, body, key, match, none)
		f.handler.ServeHTTP(w, r)
		if w.Code != status {
			t.Fatalf("label status=%d want %d: %s", w.Code, status, w.Body.String())
		}
		if strings.Contains(w.Body.String(), "unreachable.example") || strings.Contains(w.Body.String(), "docs-key") {
			t.Fatal("label response exposed connection details")
		}
		var result runtimeLabelResponse
		if err := json.Unmarshal(w.Body.Bytes(), &result); err != nil {
			t.Fatal(err)
		}
		return result
	}
	refs := make([]runtimeconfig.Ref, 2)
	for i := range refs {
		raw := fmt.Sprintf(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":"docs-%d","version":"1"},"spec":{"worker":{"mcp":{"endpoint":"https://unreachable.example/docs/mcp","credential":"docs-key","rpcTimeoutSeconds":%d},"telemetry":null}}}`, i, 60+i)
		prepared, err := runtimeconfig.PreparePublication([]byte(raw))
		if err != nil {
			t.Fatal(err)
		}
		version, err := prepared.Resolve(t.Context(), nil)
		if err != nil {
			t.Fatal(err)
		}
		f.runtimeConfigs.versions[runtimeConfigKey(version.Ref.Name, version.Ref.Version)] = version
		refs[i] = version.Ref
	}
	body := func(ref runtimeconfig.Ref) string {
		raw, _ := json.Marshal(runtimeLabelMutationRequest{Config: ref})
		return string(raw)
	}
	created := request(http.MethodPut, "/v1/operations/runtime-labels/docs", body(refs[0]), "create-docs", "", "*", 201)
	changed := request(http.MethodPut, "/v1/operations/runtime-labels/docs", body(refs[1]), "rebind-docs", `"1"`, "", 200)
	replay := request(http.MethodPut, "/v1/operations/runtime-labels/docs", body(refs[0]), "create-docs", "", "*", 201)
	if created.Summary.MCP.State != "configured" || created.Summary.MCP == changed.Summary.MCP || replay.Summary.MCP != created.Summary.MCP || replay.Config != refs[0] || replay.Revision != "1" || len(replay.Summary.OtherSections) != 1 {
		t.Fatal("replay used live connection instead of receipt")
	}
}

func TestSharedMCPReadModelSummaryCases(t *testing.T) {
	raw := contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "read-model-summary-cases.json")
	var fixture struct {
		ConsumerPreviewLimit int
		Cases                []struct {
			Name    string
			Summary any
			Valid   bool
		}
	}
	if err := json.Unmarshal(raw, &fixture); err != nil {
		t.Fatal(err)
	}
	if len(fixture.Cases) == 0 {
		t.Fatal("empty fixture")
	}
	document := loadPublicOpenAPI(t)
	if maximumMCPConsumerPreview != fixture.ConsumerPreviewLimit || document.Components.Schemas["WorkflowMCPRequirements"].Value.Properties["consumers"].Value.MaxItems == nil || *document.Components.Schemas["WorkflowMCPRequirements"].Value.Properties["consumers"].Value.MaxItems != uint64(fixture.ConsumerPreviewLimit) {
		t.Fatal("consumer preview bound drifted")
	}
	schema := document.Components.Schemas["RuntimeConfigSummary"].Value
	for _, c := range fixture.Cases {
		t.Run(c.Name, func(t *testing.T) {
			if err := schema.VisitJSON(c.Summary); (err == nil) != c.Valid {
				t.Fatalf("valid=%v want %v: %v", err == nil, c.Valid, err)
			}
		})
	}
}
