package runtimeconfig

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/helpers/cabundle"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	maxDocumentBytes = 128 * 1024
)

type optional[T any] struct {
	present bool
	null    bool
	value   T
}

func (o *optional[T]) UnmarshalJSON(data []byte) error {
	o.present = true
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		o.null = true
		return nil
	}
	return strictjson.Decode(data, &o.value)
}

type documentSource struct {
	APIVersion string         `json:"apiVersion"`
	Kind       string         `json:"kind"`
	Metadata   metadataSource `json:"metadata"`
	Spec       specSource     `json:"spec"`
}

type metadataSource struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

type specSource struct {
	Worker  optional[workerSource]  `json:"worker"`
	Planner optional[plannerSource] `json:"planner"`
}

type workerSource struct {
	LLMGateway optional[llmGatewaySource] `json:"llmGateway"`
	Telemetry  optional[telemetrySource]  `json:"telemetry"`
	HTTPProxy  optional[httpProxySource]  `json:"httpProxy"`
	Caido      optional[caidoSource]      `json:"caido"`
	Interactsh optional[interactshSource] `json:"interactsh"`
	MCP        optional[mcpSource]        `json:"mcp"`
}

type plannerSource struct {
	Telemetry optional[telemetrySource] `json:"telemetry"`
}

type llmGatewaySource struct {
	Gateway    optional[json.RawMessage] `json:"gateway"`
	Credential optional[string]          `json:"credential"`
}

type telemetrySource struct {
	Adapter             string                          `json:"adapter"`
	Endpoint            string                          `json:"endpoint"`
	Credential          optional[string]                `json:"credential"`
	FlushTimeoutSeconds optional[int]                   `json:"flushTimeoutSeconds"`
	Export              optional[telemetryExportSource] `json:"export"`
}

type telemetryRetrySource struct {
	InitialBackoffMilliseconds optional[int] `json:"initialBackoffMilliseconds"`
	MaxBackoffMilliseconds     optional[int] `json:"maxBackoffMilliseconds"`
}

type telemetryExportSource struct {
	Retry           optional[telemetryRetrySource] `json:"retry"`
	BatchSizeBytes  optional[int]                  `json:"batchSizeBytes"`
	MaxAttempts     optional[int]                  `json:"maxAttempts"`
	MaxPendingSpans optional[int]                  `json:"maxPendingSpans"`
	MaxPendingBytes optional[int]                  `json:"maxPendingBytes"`
}

type httpProxySource struct {
	Adapter     string           `json:"adapter"`
	ProxyURL    string           `json:"proxyUrl"`
	Credential  optional[string] `json:"credential"`
	CABundlePEM optional[string] `json:"caBundlePem"`
	Targets     []string         `json:"targets"`
}

type caidoSource struct {
	Adapter               string           `json:"adapter"`
	Endpoint              string           `json:"endpoint"`
	Credential            optional[string] `json:"credential"`
	CABundlePEM           optional[string] `json:"caBundlePem"`
	RequestTimeoutSeconds optional[int]    `json:"requestTimeoutSeconds"`
}

type interactshSource struct {
	Adapter               string           `json:"adapter"`
	Endpoint              string           `json:"endpoint"`
	Credential            optional[string] `json:"credential"`
	CABundlePEM           optional[string] `json:"caBundlePem"`
	RequestTimeoutSeconds optional[int]    `json:"requestTimeoutSeconds"`
}

type mcpSource struct {
	Endpoint              string           `json:"endpoint"`
	Credential            string           `json:"credential"`
	CABundlePEM           optional[string] `json:"caBundlePem"`
	ConnectTimeoutSeconds optional[int]    `json:"connectTimeoutSeconds"`
	RPCTimeoutSeconds     optional[int]    `json:"rpcTimeoutSeconds"`
}

// Credential members of a canonical RuntimeConfig document, as PostgreSQL
// text-array paths. Credential deletion checks read them from stored
// versions, so renaming a member must change its path; internal/persistence
// pins them against a canonical document.
const (
	WorkerLLMGatewayCredentialPath = "{spec,worker,llmGateway,credential}"
	WorkerTelemetryCredentialPath  = "{spec,worker,telemetry,credential}"
	WorkerHTTPProxyCredentialPath  = "{spec,worker,httpProxy,credential}"
	WorkerCaidoCredentialPath      = "{spec,worker,caido,credential}"
	WorkerInteractshCredentialPath = "{spec,worker,interactsh,credential}"
	WorkerMCPCredentialPath        = "{spec,worker,mcp,credential}"
	PlannerTelemetryCredentialPath = "{spec,planner,telemetry,credential}"
)

type GatewayResolver interface {
	ResolveLLMGateway(context.Context, string) (llmgateway.ResolvedLLMGatewayConfig, error)
}

type GatewayResolverFunc func(context.Context, string) (llmgateway.ResolvedLLMGatewayConfig, error)

func (f GatewayResolverFunc) ResolveLLMGateway(ctx context.Context, selector string) (llmgateway.ResolvedLLMGatewayConfig, error) {
	return f(ctx, selector)
}

type PreparedPublication struct {
	name             string
	version          string
	source           documentSource
	authorCanonical  []byte
	requestDigest    string
	gatewaySelectors map[string]string
}

func (p PreparedPublication) RequestDigest() string { return p.requestDigest }

// PreparePublication validates and normalizes an author request without
// consulting mutable configuration catalogs. This separation is what lets a
// service perform durable idempotency replay before Gateway resolution.
func PreparePublication(data []byte) (PreparedPublication, error) {
	if len(data) == 0 || len(data) > maxDocumentBytes || !utf8.Valid(data) {
		return PreparedPublication{}, invalid("document must be non-empty UTF-8 and at most 128 KiB")
	}
	if err := rejectInvalidUnicodeEscapes(data); err != nil {
		return PreparedPublication{}, err
	}
	if err := rejectDuplicateKeys(data); err != nil {
		return PreparedPublication{}, err
	}
	var source documentSource
	if err := strictjson.Decode(data, &source); err != nil {
		return PreparedPublication{}, invalid("document does not match the RuntimeConfig schema")
	}
	if source.APIVersion != APIVersion || source.Kind != Kind {
		return PreparedPublication{}, invalid("apiVersion and kind must be %q and %q", APIVersion, Kind)
	}
	if err := validateID("metadata.name", source.Metadata.Name, 63); err != nil {
		return PreparedPublication{}, err
	}
	if !contracts.ValidVersion(source.Metadata.Version) || len(source.Metadata.Version) > 128 {
		return PreparedPublication{}, invalid("metadata.version is invalid")
	}
	if source.Metadata.Name == BuiltInName && source.Metadata.Version == BuiltInVersion {
		return PreparedPublication{}, fmt.Errorf("%w: built-in identity cannot be published", ErrReserved)
	}
	selectors, canonicalSpec, operations, err := validateSource(source.Spec, true)
	if err != nil {
		return PreparedPublication{}, err
	}
	if operations == 0 {
		return PreparedPublication{}, invalid("spec must contain at least one patch operation")
	}
	canonical, err := strictjson.Canonical(map[string]any{
		"apiVersion": APIVersion,
		"kind":       Kind,
		"metadata":   map[string]any{"name": source.Metadata.Name, "version": source.Metadata.Version},
		"spec":       canonicalSpec,
	})
	if err != nil {
		return PreparedPublication{}, invalid("canonicalize author request")
	}
	if len(canonical) > maxDocumentBytes {
		return PreparedPublication{}, invalid("normalized document exceeds 128 KiB")
	}
	return PreparedPublication{
		name: source.Metadata.Name, version: source.Metadata.Version, source: source,
		authorCanonical: canonical, requestDigest: contentdigest.Bytes(canonical), gatewaySelectors: selectors,
	}, nil
}

func (p PreparedPublication) Resolve(ctx context.Context, resolver GatewayResolver) (Version, error) {
	if p.name == "" || len(p.authorCanonical) == 0 {
		return Version{}, invalid("publication was not prepared")
	}
	gatewayRefs := make(map[string]llmgateway.LLMGatewayConfigRef, len(p.gatewaySelectors))
	paths := make([]string, 0, len(p.gatewaySelectors))
	for path := range p.gatewaySelectors {
		paths = append(paths, path)
	}
	sort.Strings(paths)
	for _, path := range paths {
		selector := p.gatewaySelectors[path]
		if resolver == nil {
			return Version{}, invalid("Gateway resolver is required")
		}
		gateway, err := resolver.ResolveLLMGateway(ctx, selector)
		if err != nil {
			return Version{}, invalid("resolve %s", path)
		}
		if err := gateway.Validate(); err != nil || gateway.Ref.GatewayID+"@"+gateway.Ref.Version != selector {
			return Version{}, invalid("resolved %s does not match its exact selector", path)
		}
		gatewayRefs[path] = gateway.Ref
	}
	spec, canonicalSpec, _, err := materializeSource(p.source.Spec, false, gatewayRefs)
	if err != nil {
		return Version{}, err
	}
	canonical, err := strictjson.Canonical(map[string]any{
		"apiVersion": APIVersion,
		"kind":       Kind,
		"metadata":   map[string]any{"name": p.name, "version": p.version},
		"spec":       canonicalSpec,
	})
	if err != nil || len(canonical) > maxDocumentBytes {
		return Version{}, invalid("normalized immutable document is invalid")
	}
	return Version{Ref: Ref{Name: p.name, Version: p.version, Digest: contentdigest.Bytes(canonical)}, Spec: spec, CanonicalDocument: canonical}, nil
}

func DecodeStoredDocument(data []byte) (Version, error) {
	if len(data) == 0 || len(data) > maxDocumentBytes || !utf8.Valid(data) {
		return Version{}, invalid("stored document has invalid size or encoding")
	}
	if err := rejectInvalidUnicodeEscapes(data); err != nil {
		return Version{}, err
	}
	if err := rejectDuplicateKeys(data); err != nil {
		return Version{}, err
	}
	var source documentSource
	if err := strictjson.Decode(data, &source); err != nil {
		return Version{}, invalid("stored document does not match the RuntimeConfig schema")
	}
	if source.APIVersion != APIVersion || source.Kind != Kind {
		return Version{}, invalid("stored document envelope is invalid")
	}
	if err := validateID("metadata.name", source.Metadata.Name, 63); err != nil {
		return Version{}, err
	}
	if !contracts.ValidVersion(source.Metadata.Version) || len(source.Metadata.Version) > 128 {
		return Version{}, invalid("stored metadata.version is invalid")
	}
	spec, canonicalSpec, operations, err := materializeSource(source.Spec, false, nil)
	if err != nil {
		return Version{}, err
	}
	if operations == 0 && !(source.Metadata.Name == BuiltInName && source.Metadata.Version == BuiltInVersion) {
		return Version{}, invalid("only the built-in RuntimeConfig may be empty")
	}
	canonical, err := strictjson.Canonical(map[string]any{
		"apiVersion": APIVersion, "kind": Kind,
		"metadata": map[string]any{"name": source.Metadata.Name, "version": source.Metadata.Version},
		"spec":     canonicalSpec,
	})
	if err != nil || !bytes.Equal(canonical, data) {
		return Version{}, invalid("stored document is not exact normalized JCS")
	}
	return Version{Ref: Ref{Name: source.Metadata.Name, Version: source.Metadata.Version, Digest: contentdigest.Bytes(canonical)}, Spec: spec, CanonicalDocument: canonical, BuiltIn: operations == 0}, nil
}

func validateSource(source specSource, author bool) (map[string]string, map[string]any, int, error) {
	spec, canonical, operations, err := materializeSource(source, author, nil)
	_ = spec
	selectors := make(map[string]string)
	if err == nil {
		collectGatewaySelectors(source, selectors)
	}
	return selectors, canonical, operations, err
}

func materializeSource(source specSource, author bool, gatewayRefs map[string]llmgateway.LLMGatewayConfigRef) (Spec, map[string]any, int, error) {
	var result Spec
	canonical := make(map[string]any)
	operations := 0
	if source.Worker.present {
		if source.Worker.null {
			return Spec{}, nil, 0, invalid("spec.worker cannot be null")
		}
		worker, workerMap, count, err := materializeWorker(source.Worker.value, author, gatewayRefs)
		if err != nil {
			return Spec{}, nil, 0, err
		}
		if len(workerMap) == 0 {
			return Spec{}, nil, 0, invalid("spec.worker cannot be empty")
		}
		result.Worker = worker
		canonical["worker"] = workerMap
		operations += count
	}
	if source.Planner.present {
		if source.Planner.null {
			return Spec{}, nil, 0, invalid("spec.planner cannot be null")
		}
		planner := make(map[string]any)
		if source.Planner.value.Telemetry.present {
			patch, value, err := materializeTelemetry("spec.planner.telemetry", source.Planner.value.Telemetry)
			if err != nil {
				return Spec{}, nil, 0, err
			}
			result.Planner.Telemetry = patch
			planner["telemetry"] = value
			operations++
		}
		if len(planner) == 0 {
			return Spec{}, nil, 0, invalid("spec.planner cannot be empty")
		}
		canonical["planner"] = planner
	}
	return result, canonical, operations, nil
}

func materializeWorker(source workerSource, author bool, gatewayRefs map[string]llmgateway.LLMGatewayConfigRef) (WorkerPatch, map[string]any, int, error) {
	var result WorkerPatch
	canonical := make(map[string]any)
	operations := 0
	if source.LLMGateway.present {
		if source.LLMGateway.null {
			return WorkerPatch{}, nil, 0, invalid("spec.worker.llmGateway cannot be null")
		}
		patch := LLMGatewayPatch{Present: true}
		value := make(map[string]any)
		if source.LLMGateway.value.Gateway.present {
			if source.LLMGateway.value.Gateway.null {
				return WorkerPatch{}, nil, 0, invalid("spec.worker.llmGateway.gateway cannot be null")
			}
			path := "spec.worker.llmGateway.gateway"
			if author {
				var selector string
				err := json.Unmarshal(source.LLMGateway.value.Gateway.value, &selector)
				if err == nil {
					_, err = resolved.ParseSelector(selector)
				}
				if err != nil {
					return WorkerPatch{}, nil, 0, invalid("%s must be an exact selector string", path)
				}
				value["gateway"] = selector
			} else {
				var ref llmgateway.LLMGatewayConfigRef
				if gatewayRefs != nil {
					ref = gatewayRefs[path]
				} else if err := strictjson.Decode(source.LLMGateway.value.Gateway.value, &ref); err != nil {
					return WorkerPatch{}, nil, 0, invalid("%s must be an exact Gateway ref", path)
				}
				if err := ref.ValidateRef(); err != nil {
					return WorkerPatch{}, nil, 0, invalid("%s is invalid", path)
				}
				patch.Gateway = Field[llmgateway.LLMGatewayConfigRef]{Present: true, Value: ref}
				value["gateway"] = map[string]any{"gatewayId": ref.GatewayID, "version": ref.Version, "digest": ref.Digest}
			}
			operations++
		}
		if source.LLMGateway.value.Credential.present {
			patch.Credential.Present = true
			if source.LLMGateway.value.Credential.null {
				patch.Credential.Clear = true
				value["credential"] = nil
			} else {
				if err := validateID("spec.worker.llmGateway.credential", source.LLMGateway.value.Credential.value, 128); err != nil {
					return WorkerPatch{}, nil, 0, err
				}
				patch.Credential.Value = source.LLMGateway.value.Credential.value
				value["credential"] = patch.Credential.Value
			}
			operations++
		}
		if len(value) == 0 {
			return WorkerPatch{}, nil, 0, invalid("spec.worker.llmGateway cannot be empty")
		}
		result.LLMGateway = patch
		canonical["llmGateway"] = value
	}
	if source.Telemetry.present {
		patch, value, err := materializeTelemetry("spec.worker.telemetry", source.Telemetry)
		if err != nil {
			return WorkerPatch{}, nil, 0, err
		}
		result.Telemetry = patch
		canonical["telemetry"] = value
		operations++
	}
	if source.HTTPProxy.present {
		patch, value, err := materializeHTTPProxy(source.HTTPProxy)
		if err != nil {
			return WorkerPatch{}, nil, 0, err
		}
		result.HTTPProxy = patch
		canonical["httpProxy"] = value
		operations++
	}
	if source.Caido.present {
		patch, value, err := materializeCaido(source.Caido)
		if err != nil {
			return WorkerPatch{}, nil, 0, err
		}
		result.Caido = patch
		canonical["caido"] = value
		operations++
	}
	if source.Interactsh.present {
		patch, value, err := materializeInteractsh(source.Interactsh)
		if err != nil {
			return WorkerPatch{}, nil, 0, err
		}
		result.Interactsh = patch
		canonical["interactsh"] = value
		operations++
	}
	if source.MCP.present {
		patch, value, err := materializeMCP(source.MCP)
		if err != nil {
			return WorkerPatch{}, nil, 0, err
		}
		result.MCP = patch
		canonical["mcp"] = value
		operations++
	}
	return result, canonical, operations, nil
}

func materializeMCP(source optional[mcpSource]) (AtomicPatch[MCPConfig], any, error) {
	patch := AtomicPatch[MCPConfig]{Present: true}
	if source.null {
		patch.Clear = true
		return patch, nil, nil
	}
	value := source.value
	endpoint, err := contracts.ParseMCPGatewayEndpoint(value.Endpoint)
	if err != nil || validateID("spec.worker.mcp.credential", value.Credential, 128) != nil {
		return AtomicPatch[MCPConfig]{}, nil, invalid("spec.worker.mcp endpoint or credential is invalid")
	}
	if value.CABundlePEM.present && (value.CABundlePEM.null ||
		validateCABundle("spec.worker.mcp.caBundlePem", value.CABundlePEM.value) != nil) {
		return AtomicPatch[MCPConfig]{}, nil, invalid("spec.worker.mcp.caBundlePem is invalid")
	}
	connect, rpc := runtimesettings.DefaultMCPConnectTimeoutSeconds, runtimesettings.DefaultMCPRPCTimeoutSeconds
	if value.ConnectTimeoutSeconds.present {
		if value.ConnectTimeoutSeconds.null || value.ConnectTimeoutSeconds.value < 1 ||
			value.ConnectTimeoutSeconds.value > runtimesettings.MaxMCPConnectTimeoutSeconds {
			return AtomicPatch[MCPConfig]{}, nil, invalid("spec.worker.mcp.connectTimeoutSeconds is invalid")
		}
		connect = value.ConnectTimeoutSeconds.value
	}
	if value.RPCTimeoutSeconds.present {
		if value.RPCTimeoutSeconds.null || value.RPCTimeoutSeconds.value < 1 ||
			value.RPCTimeoutSeconds.value > runtimesettings.MaxMCPRPCTimeoutSeconds {
			return AtomicPatch[MCPConfig]{}, nil, invalid("spec.worker.mcp.rpcTimeoutSeconds is invalid")
		}
		rpc = value.RPCTimeoutSeconds.value
	}
	patch.Value = MCPConfig{
		Endpoint: endpoint.String(), Credential: value.Credential, CABundlePEM: value.CABundlePEM.value,
		ConnectTimeoutSeconds: connect, RPCTimeoutSeconds: rpc,
	}
	return patch, patch.Value, nil
}

func validateMCPConfig(value MCPConfig) error {
	patch, _, err := materializeMCP(optional[mcpSource]{present: true, value: mcpSource{
		Endpoint: value.Endpoint, Credential: value.Credential,
		CABundlePEM:           optional[string]{present: value.CABundlePEM != "", value: value.CABundlePEM},
		ConnectTimeoutSeconds: optional[int]{present: true, value: value.ConnectTimeoutSeconds},
		RPCTimeoutSeconds:     optional[int]{present: true, value: value.RPCTimeoutSeconds},
	}})
	if err != nil || patch.Value != value {
		return resolutionError(ResolutionInvalid, "worker.mcp", ErrInvalid)
	}
	return nil
}

func materializeTelemetry(path string, source optional[telemetrySource]) (AtomicPatch[TelemetryConfig], any, error) {
	patch := AtomicPatch[TelemetryConfig]{Present: true}
	if source.null {
		patch.Clear = true
		return patch, nil, nil
	}
	value := source.value
	if value.Adapter != "otlp-http@1" {
		return AtomicPatch[TelemetryConfig]{}, nil, invalid("%s.adapter must be otlp-http@1", path)
	}
	endpoint, err := validateURL(path+".endpoint", value.Endpoint)
	if err != nil {
		return AtomicPatch[TelemetryConfig]{}, nil, err
	}
	if value.Credential.present && value.Credential.null {
		return AtomicPatch[TelemetryConfig]{}, nil, invalid("%s.credential cannot be null", path)
	}
	if value.Credential.present {
		if err := validateID(path+".credential", value.Credential.value, 128); err != nil {
			return AtomicPatch[TelemetryConfig]{}, nil, err
		}
	}
	flush := 10
	if value.FlushTimeoutSeconds.present {
		if value.FlushTimeoutSeconds.null || value.FlushTimeoutSeconds.value < 1 || value.FlushTimeoutSeconds.value > 10 {
			return AtomicPatch[TelemetryConfig]{}, nil, invalid("%s.flushTimeoutSeconds must be from 1 through 10", path)
		}
		flush = value.FlushTimeoutSeconds.value
	}
	patch.Value = TelemetryConfig{Adapter: value.Adapter, Endpoint: endpoint, Credential: value.Credential.value, FlushTimeoutSeconds: flush}
	canonical := map[string]any{"adapter": value.Adapter, "endpoint": endpoint, "flushTimeoutSeconds": flush}
	if value.Credential.present {
		canonical["credential"] = value.Credential.value
	}
	if value.Export.present {
		if path != "spec.worker.telemetry" || value.Export.null {
			return AtomicPatch[TelemetryConfig]{}, nil, invalid("%s.export is only supported as a Worker telemetry object", path)
		}
		export := runtimesettings.DefaultTelemetryExportSettings()
		fields := []struct {
			name   string
			source optional[int]
			target *int
		}{
			{"batchSizeBytes", value.Export.value.BatchSizeBytes, &export.BatchSizeBytes},
			{"maxAttempts", value.Export.value.MaxAttempts, &export.MaxAttempts},
			{"maxPendingSpans", value.Export.value.MaxPendingSpans, &export.MaxPendingSpans},
			{"maxPendingBytes", value.Export.value.MaxPendingBytes, &export.MaxPendingBytes},
		}
		for _, field := range fields {
			if field.source.present {
				if field.source.null {
					return AtomicPatch[TelemetryConfig]{}, nil, invalid("%s.export.%s cannot be null", path, field.name)
				}
				*field.target = field.source.value
			}
		}
		if value.Export.value.Retry.present {
			source := value.Export.value.Retry
			if source.null {
				return AtomicPatch[TelemetryConfig]{}, nil, invalid("%s.export.retry cannot be null", path)
			}
			retry := runtimesettings.DefaultTelemetryRetrySettings()
			for _, setting := range []struct {
				source optional[int]
				target *int
			}{
				{source.value.InitialBackoffMilliseconds, &retry.InitialBackoffMilliseconds},
				{source.value.MaxBackoffMilliseconds, &retry.MaxBackoffMilliseconds},
			} {
				if setting.source.null {
					return AtomicPatch[TelemetryConfig]{}, nil, invalid("%s.export.retry fields cannot be null", path)
				}
				if setting.source.present {
					*setting.target = setting.source.value
				}
			}
			export.Retry = &retry
		}
		if err := export.Validate(); err != nil {
			return AtomicPatch[TelemetryConfig]{}, nil, invalid("%s.export: %v", path, err)
		}
		patch.Value.Export = &export
		canonical["export"] = export
	}
	return patch, canonical, nil
}

func materializeHTTPProxy(source optional[httpProxySource]) (AtomicPatch[HTTPProxyConfig], any, error) {
	patch := AtomicPatch[HTTPProxyConfig]{Present: true}
	if source.null {
		patch.Clear = true
		return patch, nil, nil
	}
	value := source.value
	if value.Adapter != "http-proxy@1" {
		return AtomicPatch[HTTPProxyConfig]{}, nil, invalid("spec.worker.httpProxy.adapter must be http-proxy@1")
	}
	proxyURL, err := validateURL("spec.worker.httpProxy.proxyUrl", value.ProxyURL)
	if err != nil {
		return AtomicPatch[HTTPProxyConfig]{}, nil, err
	}
	if value.Credential.present && value.Credential.null {
		return AtomicPatch[HTTPProxyConfig]{}, nil, invalid("spec.worker.httpProxy.credential cannot be null")
	}
	if value.Credential.present {
		if err := validateID("spec.worker.httpProxy.credential", value.Credential.value, 128); err != nil {
			return AtomicPatch[HTTPProxyConfig]{}, nil, err
		}
	}
	if value.CABundlePEM.present && value.CABundlePEM.null {
		return AtomicPatch[HTTPProxyConfig]{}, nil, invalid("spec.worker.httpProxy.caBundlePem cannot be null")
	}
	if value.CABundlePEM.present {
		if err := validateCABundle("spec.worker.httpProxy.caBundlePem", value.CABundlePEM.value); err != nil {
			return AtomicPatch[HTTPProxyConfig]{}, nil, err
		}
	}
	if len(value.Targets) == 0 {
		return AtomicPatch[HTTPProxyConfig]{}, nil, invalid("spec.worker.httpProxy.targets must not be empty")
	}
	allowed := map[string]bool{"llm-gateway": true, "tool-http": true, "tool-subprocess": true}
	seen := make(map[string]bool, len(value.Targets))
	for _, target := range value.Targets {
		if !allowed[target] || seen[target] {
			return AtomicPatch[HTTPProxyConfig]{}, nil, invalid("spec.worker.httpProxy.targets contains an invalid or duplicate target")
		}
		seen[target] = true
	}
	targets := append([]string(nil), value.Targets...)
	sort.Strings(targets)
	patch.Value = HTTPProxyConfig{Adapter: value.Adapter, ProxyURL: proxyURL, Credential: value.Credential.value, CABundlePEM: value.CABundlePEM.value, Targets: targets}
	canonical := map[string]any{"adapter": value.Adapter, "proxyUrl": proxyURL, "targets": targets}
	if value.Credential.present {
		canonical["credential"] = value.Credential.value
	}
	if value.CABundlePEM.present {
		canonical["caBundlePem"] = value.CABundlePEM.value
	}
	return patch, canonical, nil
}

func materializeCaido(source optional[caidoSource]) (AtomicPatch[CaidoConfig], any, error) {
	patch := AtomicPatch[CaidoConfig]{Present: true}
	if source.null {
		patch.Clear = true
		return patch, nil, nil
	}
	value := source.value
	if value.Adapter != string(runtimesettings.RuntimeAdapterCaidoGraphQL) {
		return AtomicPatch[CaidoConfig]{}, nil, invalid("spec.worker.caido.adapter must be caido-graphql@1")
	}
	endpoint, err := validateURL("spec.worker.caido.endpoint", value.Endpoint)
	if err != nil {
		return AtomicPatch[CaidoConfig]{}, nil, err
	}
	if value.Credential.present && value.Credential.null {
		return AtomicPatch[CaidoConfig]{}, nil, invalid("spec.worker.caido.credential cannot be null")
	}
	if value.Credential.present {
		if err := validateID("spec.worker.caido.credential", value.Credential.value, 128); err != nil {
			return AtomicPatch[CaidoConfig]{}, nil, err
		}
	}
	if value.CABundlePEM.present && value.CABundlePEM.null {
		return AtomicPatch[CaidoConfig]{}, nil, invalid("spec.worker.caido.caBundlePem cannot be null")
	}
	if value.CABundlePEM.present {
		if err := validateCABundle("spec.worker.caido.caBundlePem", value.CABundlePEM.value); err != nil {
			return AtomicPatch[CaidoConfig]{}, nil, invalid("spec.worker.caido.caBundlePem is invalid")
		}
	}
	timeout := 0
	if value.RequestTimeoutSeconds.present {
		if value.RequestTimeoutSeconds.null || value.RequestTimeoutSeconds.value < 1 || value.RequestTimeoutSeconds.value > runtimesettings.MaxCaidoRequestTimeoutSeconds {
			return AtomicPatch[CaidoConfig]{}, nil, invalid("spec.worker.caido.requestTimeoutSeconds must be from 1 through 120")
		}
		timeout = value.RequestTimeoutSeconds.value
	}
	patch.Value = CaidoConfig{
		Adapter: value.Adapter, Endpoint: endpoint, Credential: value.Credential.value,
		CABundlePEM: value.CABundlePEM.value, RequestTimeoutSeconds: timeout,
	}
	canonical := map[string]any{"adapter": value.Adapter, "endpoint": endpoint}
	if value.Credential.present {
		canonical["credential"] = value.Credential.value
	}
	if value.CABundlePEM.present {
		canonical["caBundlePem"] = value.CABundlePEM.value
	}
	if value.RequestTimeoutSeconds.present {
		canonical["requestTimeoutSeconds"] = timeout
	}
	return patch, canonical, nil
}

func materializeInteractsh(source optional[interactshSource]) (AtomicPatch[InteractshConfig], any, error) {
	patch := AtomicPatch[InteractshConfig]{Present: true}
	if source.null {
		patch.Clear = true
		return patch, nil, nil
	}
	value := source.value
	if value.Adapter != string(runtimesettings.RuntimeAdapterInteractshHTTP) {
		return AtomicPatch[InteractshConfig]{}, nil, invalid("spec.worker.interactsh.adapter must be interactsh-http@1")
	}
	endpoint, err := validateURL("spec.worker.interactsh.endpoint", value.Endpoint)
	if err != nil {
		return AtomicPatch[InteractshConfig]{}, nil, err
	}
	if value.Credential.present && value.Credential.null {
		return AtomicPatch[InteractshConfig]{}, nil, invalid("spec.worker.interactsh.credential cannot be null")
	}
	if value.Credential.present {
		if err := validateID("spec.worker.interactsh.credential", value.Credential.value, 128); err != nil {
			return AtomicPatch[InteractshConfig]{}, nil, err
		}
	}
	if value.CABundlePEM.present && value.CABundlePEM.null {
		return AtomicPatch[InteractshConfig]{}, nil, invalid("spec.worker.interactsh.caBundlePem cannot be null")
	}
	if value.CABundlePEM.present {
		if err := validateCABundle("spec.worker.interactsh.caBundlePem", value.CABundlePEM.value); err != nil {
			return AtomicPatch[InteractshConfig]{}, nil, invalid("spec.worker.interactsh.caBundlePem is invalid")
		}
	}
	timeout := 0
	if value.RequestTimeoutSeconds.present {
		if value.RequestTimeoutSeconds.null || value.RequestTimeoutSeconds.value < 1 || value.RequestTimeoutSeconds.value > runtimesettings.MaxInteractshRequestTimeoutSeconds {
			return AtomicPatch[InteractshConfig]{}, nil, invalid("spec.worker.interactsh.requestTimeoutSeconds must be from 1 through 120")
		}
		timeout = value.RequestTimeoutSeconds.value
	}
	patch.Value = InteractshConfig{
		Adapter: value.Adapter, Endpoint: endpoint, Credential: value.Credential.value,
		CABundlePEM: value.CABundlePEM.value, RequestTimeoutSeconds: timeout,
	}
	timeoutForValidation := timeout
	if timeoutForValidation == 0 {
		timeoutForValidation = runtimesettings.MaxInteractshRequestTimeoutSeconds
	}
	if err := (runtimesettings.InteractshSettings{Adapter: runtimesettings.RuntimeAdapterInteractshHTTP, Endpoint: endpoint, RequestTimeoutSeconds: timeoutForValidation}).Validate(); err != nil {
		return AtomicPatch[InteractshConfig]{}, nil, invalid("spec.worker.interactsh.endpoint requires a callback DNS hostname")
	}
	canonical := map[string]any{"adapter": value.Adapter, "endpoint": endpoint}
	if value.Credential.present {
		canonical["credential"] = value.Credential.value
	}
	if value.CABundlePEM.present {
		canonical["caBundlePem"] = value.CABundlePEM.value
	}
	if value.RequestTimeoutSeconds.present {
		canonical["requestTimeoutSeconds"] = timeout
	}
	return patch, canonical, nil
}

func collectGatewaySelectors(source specSource, result map[string]string) {
	if !source.Worker.present || source.Worker.null || !source.Worker.value.LLMGateway.present || source.Worker.value.LLMGateway.null {
		return
	}
	raw := source.Worker.value.LLMGateway.value.Gateway
	if !raw.present || raw.null {
		return
	}
	var selector string
	if json.Unmarshal(raw.value, &selector) == nil {
		result["spec.worker.llmGateway.gateway"] = selector
	}
}

func validateID(field, value string, maximum int) error {
	if !contracts.ValidIdentifier(value) || len(value) > maximum {
		return invalid("%s is invalid", field)
	}
	return nil
}

func validateRef(ref Ref) error {
	if err := validateID("RuntimeConfig name", ref.Name, 63); err != nil || !contracts.ValidVersion(ref.Version) || len(ref.Version) > 128 || !contentdigest.Valid(ref.Digest) {
		return invalid("RuntimeConfig ref is invalid")
	}
	return nil
}

// ValidateLabel checks the Runtime label grammar: an identifier of at most 63
// characters.
// ValidateLabel checks the Runtime label grammar (RCF-R117), which the
// default label has too.
func ValidateLabel(label string) error {
	if !runtimesettings.ValidRuntimeLabel(label) {
		return invalid("RuntimeConfig label is invalid")
	}
	return nil
}

func validateURL(field, raw string) (string, error) {
	parsed, err := contracts.ParseRuntimeEndpoint(field, raw)
	if err != nil {
		return "", invalid("%s is invalid", field)
	}
	return parsed.String(), nil
}

func validateCABundle(field, raw string) error {
	if err := cabundle.Validate(raw); err != nil {
		return invalid("%s is invalid", field)
	}
	return nil
}

func rejectDuplicateKeys(data []byte) error {
	switch err := strictjson.RejectDuplicateKeys(data); {
	case err == nil:
		return nil
	case errors.Is(err, strictjson.ErrDuplicateKey):
		return invalid("document contains a duplicate object key")
	case errors.Is(err, strictjson.ErrTrailingData):
		return invalid("document contains trailing JSON")
	default:
		return invalid("document is not valid JSON")
	}
}

// encoding/json replaces isolated UTF-16 surrogate escapes with U+FFFD. JCS
// requires I-JSON scalar values instead, so reject them before decoding loses
// that distinction.
func rejectInvalidUnicodeEscapes(data []byte) error {
	if !strictjson.ValidUnicodeEscapes(data) {
		return invalid("document contains an invalid Unicode scalar value")
	}
	return nil
}

// DigestIdempotencyKey returns the digest a Runtime management receipt keeps
// of an operator's key, which must be in the public Idempotency-Key grammar.
func DigestIdempotencyKey(value string) (string, error) {
	if !contracts.ValidIdempotencyKey(value) {
		return "", invalid("idempotency key is invalid")
	}
	return contentdigest.Bytes([]byte(value)), nil
}

func invalid(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrInvalid, fmt.Sprintf(format, args...))
}
