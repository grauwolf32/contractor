package runtimeconfig

import (
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
)

func mcpVersion(t *testing.T, name, block string) Version {
	t.Helper()
	prepared, err := PreparePublication([]byte(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":"` + name + `","version":"1"},"spec":{"worker":{"mcp":` + block + `}}}`))
	if err != nil {
		t.Fatal(err)
	}
	version, err := prepared.Resolve(t.Context(), nil)
	if err != nil {
		t.Fatal(err)
	}
	return version
}

func TestMCPNormalizeDefaultsClearAndExactEndpoint(t *testing.T) {
	const block = `{"endpoint":"https://gateway.example/docs/mcp/","credential":"docs-key"}`
	first := mcpVersion(t, "docs", block)
	second := mcpVersion(t, "docs", `{"endpoint":"https://gateway.example/docs/mcp/","credential":"docs-key","connectTimeoutSeconds":10,"rpcTimeoutSeconds":60}`)
	if first.Ref != second.Ref || !reflect.DeepEqual(first.CanonicalDocument, second.CanonicalDocument) {
		t.Fatal("equivalent MCP defaults changed the digest")
	}
	decoded, err := DecodeStoredDocument(first.CanonicalDocument)
	if err != nil || decoded.Spec.Worker.MCP.Value.Endpoint != "https://gateway.example/docs/mcp/" ||
		decoded.Spec.Worker.MCP.Value.ConnectTimeoutSeconds != 10 || decoded.Spec.Worker.MCP.Value.RPCTimeoutSeconds != 60 {
		t.Fatalf("MCP normalized read failed: %v", err)
	}
	cleared := mcpVersion(t, "clear", "null")
	if !cleared.Spec.Worker.MCP.Present || !cleared.Spec.Worker.MCP.Clear {
		t.Fatal("MCP null did not remain an explicit clear")
	}
	for _, endpoint := range []string{"http://127.0.0.1:8000/mcp/", "http://[::1]:8000/mcp"} {
		mcpVersion(t, "loopback", `{"endpoint":"`+endpoint+`","credential":"docs-key"}`)
	}
}

func TestMCPStrictWriteAndReadRejectMalformedConfiguration(t *testing.T) {
	valid := map[string]any{"endpoint": "https://gateway.example/docs/mcp", "credential": "docs-key"}
	for name, changed := range map[string]map[string]any{
		"http-public":   {"endpoint": "http://gateway.example/mcp"},
		"http-private":  {"endpoint": "http://192.168.1.2/mcp"},
		"http-hostname": {"endpoint": "http://localhost/mcp"},
		"userinfo":      {"endpoint": "https://key@gateway.example/mcp"},
		"query":         {"endpoint": "https://gateway.example/mcp?token=forbidden"},
		"fragment":      {"endpoint": "https://gateway.example/mcp#fragment"},
		"missing-key":   {"credential": nil}, "empty-key": {"credential": ""},
		"unknown":      {"headers": map[string]string{"Authorization": "forbidden"}},
		"zero-connect": {"connectTimeoutSeconds": 0}, "large-connect": {"connectTimeoutSeconds": 61},
		"null-connect": {"connectTimeoutSeconds": nil}, "fraction-connect": {"connectTimeoutSeconds": 1.5},
		"zero-rpc": {"rpcTimeoutSeconds": 0}, "large-rpc": {"rpcTimeoutSeconds": 601},
		"null-rpc": {"rpcTimeoutSeconds": nil}, "null-ca": {"caBundlePem": nil},
		"invalid-ca": {"caBundlePem": "not a certificate"},
	} {
		t.Run(name, func(t *testing.T) {
			block := map[string]any{}
			for key, value := range valid {
				block[key] = value
			}
			for key, value := range changed {
				block[key] = value
			}
			encoded, _ := json.Marshal(block)
			document := []byte(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":"docs","version":"1"},"spec":{"worker":{"mcp":` + string(encoded) + `}}}`)
			if _, err := PreparePublication(document); !errors.Is(err, ErrInvalid) {
				t.Fatalf("write accepted invalid MCP: %v", err)
			}
			if _, err := DecodeStoredDocument(document); !errors.Is(err, ErrInvalid) {
				t.Fatalf("read accepted invalid MCP: %v", err)
			}
		})
	}
	for _, suffix := range []string{`,"endpoint":"https://other.example/mcp"`, `,"Endpoint":"https://other.example/mcp"`} {
		document := []byte(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":"docs","version":"1"},"spec":{"worker":{"mcp":{"endpoint":"https://gateway.example/mcp","credential":"docs-key"` + suffix + `}}}}`)
		if _, err := PreparePublication(document); err == nil {
			t.Fatal("duplicate or case-aliased endpoint accepted")
		}
	}
}

func TestMCPAtomicMergeAndAgentExclusion(t *testing.T) {
	left := mcpVersion(t, "left", `{"endpoint":"https://gateway.example/docs/mcp","credential":"docs-key"}`)
	right := mcpVersion(t, "right", `{"endpoint":"https://gateway.example/docs/mcp","credential":"docs-key"}`)
	entries := []LayerEntry{{Label: "left", Ref: left.Ref, Spec: left.Spec}, {Label: "right", Ref: right.Ref, Spec: right.Spec}}
	merged, err := MergeSameLayer(entries)
	if err != nil || merged.Worker.MCP != left.Spec.Worker.MCP {
		t.Fatalf("equal MCP merge: %v", err)
	}
	for _, replacement := range []string{"null", `{"endpoint":"https://other.example/mcp","credential":"docs-key"}`} {
		other := mcpVersion(t, "other", replacement)
		entries[1] = LayerEntry{Label: "other", Ref: other.Ref, Spec: other.Spec}
		for i := 0; i < 2; i++ {
			if _, err := MergeSameLayer(entries); !errors.Is(err, ErrConflict) {
				t.Fatalf("MCP conflict lost: %v", err)
			}
			entries[0], entries[1] = entries[1], entries[0]
		}
	}
	for _, version := range []Version{left, mcpVersion(t, "clear", "null")} {
		// Mixed and clearing profiles cannot bypass the physical-Agent exclusion.
		version.Spec.Worker.Telemetry = AtomicPatch[TelemetryConfig]{Present: true, Clear: true}
		if err := validateAgentLayer([]Binding{{Label: "docs", Ref: version.Ref}}, map[Ref]Version{version.Ref: version}); !errors.Is(err, ErrAgentLabelNotApplicable) {
			t.Fatalf("MCP Agent assignment accepted: %v", err)
		}
	}
	llm, runtime := map[string]struct{}{}, map[string]struct{}{}
	collectCredentialIDs(left.Spec, llm, runtime)
	if len(runtime) != 1 {
		t.Fatal("MCP credential was omitted from snapshot dependency index")
	}
	if _, ok := runtime["docs-key"]; !ok {
		t.Fatal("wrong MCP credential pin")
	}
}

func TestMCPResolutionRetainsEqualSourcesAndAtomicOverride(t *testing.T) {
	input := resolverInput()
	input.MCP = true
	first := mcpVersion(t, "first", `{"endpoint":"https://gateway.example/mcp","credential":"docs-key"}`)
	second := mcpVersion(t, "second", `{"endpoint":"https://gateway.example/mcp","credential":"docs-key"}`)
	input.RunLabels = []PinnedRuntimeConfig{{Label: "first", BindingRevision: 1, Config: first.Ref, Spec: first.Spec}, {Label: "second", BindingRevision: 1, Config: second.Ref, Spec: second.Spec}}
	input.RuntimeCredentials["docs-key"] = runtimesettings.RuntimeCredentialMCPGatewayKey
	resolved, err := ResolveRuntimeConfig(input)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.MCP == nil || resolved.MCP.Endpoint != "https://gateway.example/mcp" || len(resolved.Origins.MCP.Configs) != 2 {
		t.Fatal("MCP resolution lost value or equal sources")
	}
	if strings.Contains(resolved.String(), "gateway.example") {
		t.Fatal("MCP endpoint exposed through resolution formatting")
	}
	invalid := resolved.Clone()
	invalid.Origins.MCP.Layer = LayerAgentLabels
	if err := invalid.Validate(); !errors.Is(err, ErrInvalid) {
		t.Fatalf("stored Agent MCP origin was accepted: %v", err)
	}
	if resolved.Origins.MCP.Layer != LayerRunLabels {
		t.Fatal("cloning shared mutable MCP origins")
	}
	input.RunLabels[0].Spec.Worker.MCP = AtomicPatch[MCPConfig]{Present: true, Clear: true}
	if _, err := ResolveRuntimeConfig(input); !errors.Is(err, ErrConflict) {
		t.Fatalf("clear/object conflict accepted: %v", err)
	}
}

func TestSharedMCPGatewayConnectionCases(t *testing.T) {
	var fixture struct {
		Connections []struct {
			Name       string          `json:"name"`
			Valid      bool            `json:"valid"`
			Block      json.RawMessage `json:"block"`
			Normalized json.RawMessage `json:"normalized"`
		} `json:"connections"`
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "connection-and-credential-cases.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	for _, c := range fixture.Connections {
		t.Run(c.Name, func(t *testing.T) {
			document := []byte(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":"docs","version":"1"},"spec":{"worker":{"mcp":` + string(c.Block) + `}}}`)
			prepared, err := PreparePublication(document)
			if (err == nil) != c.Valid {
				t.Fatalf("publication validity = %v, want %v", err == nil, c.Valid)
			}
			if !c.Valid {
				return
			}
			version, err := prepared.Resolve(t.Context(), nil)
			if err != nil {
				t.Fatal(err)
			}
			var actual map[string]any
			if err := json.Unmarshal(version.CanonicalDocument, &actual); err != nil {
				t.Fatal(err)
			}
			var expected any
			if err := json.Unmarshal(c.Normalized, &expected); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(actual["spec"].(map[string]any)["worker"].(map[string]any)["mcp"], expected) {
				t.Fatal("MCP normalization differs from shared contract")
			}
		})
	}
}

func TestMCPResolutionAtLabelLimitAndWholeBlockReplacement(t *testing.T) {
	input := resolverInput()
	input.MCP = true
	base := mcpVersion(t, "base", `{"endpoint":"https://base.example/mcp","credential":"base-key","connectTimeoutSeconds":1,"rpcTimeoutSeconds":600}`)
	input.Default.Spec.Worker.MCP = base.Spec.Worker.MCP
	input.RuntimeCredentials["base-key"] = runtimesettings.RuntimeCredentialMCPGatewayKey
	input.RuntimeCredentials["docs-key"] = runtimesettings.RuntimeCredentialMCPGatewayKey
	for i := 0; i < 32; i++ {
		name := fmt.Sprintf("docs-%02d", i)
		version := mcpVersion(t, name, `{"endpoint":"https://gateway.example/mcp","credential":"docs-key"}`)
		input.RunLabels = append(input.RunLabels, PinnedRuntimeConfig{Label: name, BindingRevision: 1, Config: version.Ref, Spec: version.Spec})
	}
	result, err := ResolveRuntimeConfig(input)
	if err != nil {
		t.Fatal(err)
	}
	if result.MCP.ConnectTimeoutSeconds != 10 || result.MCP.RPCTimeoutSeconds != 60 || len(result.Origins.MCP.Configs) != 32 {
		t.Fatal("MCP block inherited lower-layer fields or lost equal sources")
	}
	for i, j := 0, len(input.RunLabels)-1; i < j; i, j = i+1, j-1 {
		input.RunLabels[i], input.RunLabels[j] = input.RunLabels[j], input.RunLabels[i]
	}
	again, err := ResolveRuntimeConfig(input)
	if err != nil || !reflect.DeepEqual(result, again) {
		t.Fatalf("label order changed MCP resolution: %v", err)
	}
	over := input.RunLabels[0]
	over.Label = "over-limit"
	input.RunLabels = append(input.RunLabels, over)
	if _, err := ResolveRuntimeConfig(input); !errors.Is(err, ErrInvalid) {
		t.Fatalf("over-limit labels accepted: %v", err)
	}
}
