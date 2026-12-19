package runtimesettings

// Secret-bearing Runtime settings delivered with an allocation: telemetry,
// HTTP proxy, Caido, HTTP origin target, and the resolved RuntimeConfig
// provenance they are pinned by.
// Mirrors the Python runtime's contracts/settings.py.

import (
	"net"
	"net/url"
	"regexp"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/helpers/sourcezip"
)

// Byte bounds of the secret field values RuntimeSettings carries: a bearer or
// Interactsh token (LIM-RCF-24) and one OTLP header value (LIM-RCF-21).
const (
	maxBearerTokenBytes          = 8192
	maxTelemetryHeaderValueBytes = 4096
)

// validFieldValue reports whether a secret field value is within its byte
// bound and is sent unchanged as an HTTP field value.
func validFieldValue(value string, maximum int) bool {
	return len(value) <= maximum && contracts.ValidCredentialFieldValue(value)
}

var headerNamePattern = regexp.MustCompile(`^[!#$%&'*+\-.^_` + "`" + `|~0-9A-Za-z]+$`)

var forbiddenRuntimeHeaderNames = map[string]struct{}{
	"connection": {}, "content-length": {}, "host": {}, "keep-alive": {},
	"proxy-authenticate": {}, "proxy-authorization": {}, "proxy-connection": {},
	"te": {}, "trailer": {}, "transfer-encoding": {}, "upgrade": {},
}

const (
	ProxyTargetLLMGateway     HTTPProxyTarget = "llm-gateway"
	ProxyTargetToolHTTP       HTTPProxyTarget = "tool-http"
	ProxyTargetToolSubprocess HTTPProxyTarget = "tool-subprocess"
)

type TelemetrySettings struct {
	Adapter             RuntimeAdapterRef                 `json:"adapter" strictjson:"required"`
	Endpoint            string                            `json:"endpoint" strictjson:"required"`
	Headers             map[string]contracts.SecretString `json:"headers" strictjson:"required"`
	FlushTimeoutSeconds int                               `json:"flushTimeoutSeconds" strictjson:"required"`
	Export              *TelemetryExport                  `json:"export" strictjson:"required"`
}

func (s TelemetrySettings) Validate() error {
	if s.Adapter != RuntimeAdapterOTLPHTTP {
		return contracts.Invalidf("telemetry adapter must be otlp-http@1")
	}
	if _, err := contracts.ParseRuntimeEndpoint("telemetry.endpoint", s.Endpoint); err != nil {
		return err
	}
	if s.Headers == nil || len(s.Headers) > 32 {
		return contracts.Invalidf("telemetry headers must be a non-null map with at most 32 entries")
	}
	total := 0
	for name, value := range s.Headers {
		lower := strings.ToLower(name)
		if len(name) == 0 || len(name) > 64 || !headerNamePattern.MatchString(name) ||
			strings.ContainsAny(name, "\r\n") {
			return contracts.Invalidf("telemetry header name is invalid")
		}
		if _, forbidden := forbiddenRuntimeHeaderNames[lower]; forbidden {
			return contracts.Invalidf("telemetry header is forbidden")
		}
		secret := value.Reveal()
		if !validFieldValue(secret, maxTelemetryHeaderValueBytes) {
			return contracts.Invalidf("telemetry header value is invalid")
		}
		total += len(secret)
	}
	if total > 16*1024 {
		return contracts.Invalidf("telemetry header values exceed 16 KiB")
	}
	if s.FlushTimeoutSeconds < 1 || s.FlushTimeoutSeconds > 10 {
		return contracts.Invalidf("telemetry flushTimeoutSeconds must be from 1 through 10")
	}
	// The Server pins every export value (RCF-R102): the allocation wire always
	// carries the export block and its retry object, which a RuntimeConfig may
	// omit, and the Runtime has no defaults of its own.
	if s.Export == nil {
		return contracts.Invalidf("telemetry export and its retry settings are required")
	}
	return s.Export.Validate()
}

type HTTPProxyBasicAuth struct {
	Username contracts.SecretString `json:"username" strictjson:"required"`
	Password contracts.SecretString `json:"password" strictjson:"required"`
}

type HTTPProxyTarget string

type HTTPProxySettings struct {
	Adapter     RuntimeAdapterRef       `json:"adapter" strictjson:"required"`
	ProxyURL    string                  `json:"proxyUrl" strictjson:"required"`
	BasicAuth   *HTTPProxyBasicAuth     `json:"basicAuth,omitempty" strictjson:"nullable"`
	BearerToken *contracts.SecretString `json:"bearerToken,omitempty" strictjson:"nullable"`
	CABundlePEM *string                 `json:"caBundlePem,omitempty" strictjson:"nullable"`
	Targets     []HTTPProxyTarget       `json:"targets" strictjson:"required"`
}

// MaxCaidoRequestTimeoutSeconds bounds the Caido GraphQL request contract.
const MaxCaidoRequestTimeoutSeconds = 120

type CaidoSettings struct {
	Adapter               RuntimeAdapterRef       `json:"adapter" strictjson:"required"`
	Endpoint              string                  `json:"endpoint" strictjson:"required"`
	BearerToken           *contracts.SecretString `json:"bearerToken,omitempty" strictjson:"nullable"`
	CABundlePEM           *string                 `json:"caBundlePem,omitempty" strictjson:"nullable"`
	RequestTimeoutSeconds int                     `json:"requestTimeoutSeconds" strictjson:"required"`
}

func (s CaidoSettings) Validate() error {
	if s.Adapter != RuntimeAdapterCaidoGraphQL {
		return contracts.Invalidf("Caido adapter must be caido-graphql@1")
	}
	if _, err := contracts.ParseRuntimeEndpoint("caido.endpoint", s.Endpoint); err != nil {
		return err
	}
	if s.BearerToken != nil && !validFieldValue(s.BearerToken.Reveal(), maxBearerTokenBytes) {
		return contracts.Invalidf("Caido bearerToken is invalid")
	}
	if s.CABundlePEM != nil {
		if err := validateCABundle("Caido", *s.CABundlePEM); err != nil {
			return err
		}
	}
	if s.RequestTimeoutSeconds < 1 || s.RequestTimeoutSeconds > MaxCaidoRequestTimeoutSeconds {
		return contracts.Invalidf("Caido requestTimeoutSeconds must be from 1 through 120")
	}
	return nil
}

// MaxInteractshRequestTimeoutSeconds bounds the Interactsh GraphQL request contract.
const MaxInteractshRequestTimeoutSeconds = 120

type InteractshSettings struct {
	Adapter               RuntimeAdapterRef       `json:"adapter" strictjson:"required"`
	Endpoint              string                  `json:"endpoint" strictjson:"required"`
	Token                 *contracts.SecretString `json:"token,omitempty" strictjson:"nullable"`
	CABundlePEM           *string                 `json:"caBundlePem,omitempty" strictjson:"nullable"`
	RequestTimeoutSeconds int                     `json:"requestTimeoutSeconds" strictjson:"required"`
}

func (s InteractshSettings) Validate() error {
	if s.Adapter != RuntimeAdapterInteractshHTTP {
		return contracts.Invalidf("Interactsh adapter must be interactsh-http@1")
	}
	if _, err := contracts.ParseRuntimeEndpoint("interactsh.endpoint", s.Endpoint); err != nil {
		return err
	}
	parsed, _ := url.Parse(s.Endpoint)
	host := parsed.Hostname()
	if net.ParseIP(host) != nil || strings.Trim(host, "0123456789.") == "" || len(host) > 219 || !regexp.MustCompile(`^[a-zA-Z0-9](?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?$`).MatchString(host) {
		return contracts.Invalidf("Interactsh endpoint requires a callback DNS hostname")
	}
	for _, label := range strings.Split(host, ".") {
		if len(label) == 0 || len(label) > 63 || strings.HasPrefix(label, "-") || strings.HasSuffix(label, "-") {
			return contracts.Invalidf("Interactsh callback hostname is invalid")
		}
	}
	if s.Token != nil && !validFieldValue(s.Token.Reveal(), maxBearerTokenBytes) {
		return contracts.Invalidf("Interactsh token is invalid")
	}
	if s.CABundlePEM != nil {
		if err := validateCABundle("Interactsh", *s.CABundlePEM); err != nil {
			return err
		}
	}
	if s.RequestTimeoutSeconds < 1 || s.RequestTimeoutSeconds > MaxInteractshRequestTimeoutSeconds {
		return contracts.Invalidf("Interactsh requestTimeoutSeconds must be from 1 through 120")
	}
	return nil
}

func (s HTTPProxySettings) Validate() error {
	if s.Adapter != RuntimeAdapterHTTPProxy {
		return contracts.Invalidf("HTTP proxy adapter must be http-proxy@1")
	}
	if _, err := contracts.ParseRuntimeEndpoint("httpProxy.proxyUrl", s.ProxyURL); err != nil {
		return err
	}
	if s.BasicAuth != nil && s.BearerToken != nil {
		return contracts.Invalidf("HTTP proxy basicAuth and bearerToken are mutually exclusive")
	}
	if s.BasicAuth != nil {
		username, password := s.BasicAuth.Username.Reveal(), s.BasicAuth.Password.Reveal()
		if len(username) < 1 || len(username) > 256 || len(password) < 1 || len(password) > 8192 {
			return contracts.Invalidf("HTTP proxy basicAuth is outside its size bound")
		}
	}
	if s.BearerToken != nil && !validFieldValue(s.BearerToken.Reveal(), maxBearerTokenBytes) {
		return contracts.Invalidf("HTTP proxy bearerToken is invalid")
	}
	if s.CABundlePEM != nil {
		if err := validateCABundle("HTTP proxy", *s.CABundlePEM); err != nil {
			return err
		}
	}
	if len(s.Targets) == 0 || len(s.Targets) > 3 {
		return contracts.Invalidf("HTTP proxy targets must be a non-empty subset")
	}
	previous := ""
	for _, target := range s.Targets {
		switch target {
		case ProxyTargetLLMGateway, ProxyTargetToolHTTP, ProxyTargetToolSubprocess:
		default:
			return contracts.Invalidf("HTTP proxy target is invalid")
		}
		if string(target) <= previous {
			return contracts.Invalidf("HTTP proxy targets must be sorted and unique")
		}
		previous = string(target)
	}
	return nil
}

type RuntimeSettings struct {
	HTTPIdentities      map[string]HTTPIdentityMaterial `json:"httpIdentities,omitempty"`
	SourceArchiveLimits *sourcezip.Limits               `json:"sourceArchiveLimits,omitempty" strictjson:"nullable"`
	LLMRecovery         bool                            `json:"llmRecovery,omitempty"`
	LLMGatewayURL       string                          `json:"llmGatewayUrl,omitempty"`
	LLMGatewayToken     *contracts.SecretString         `json:"llmGatewayToken,omitempty" strictjson:"nullable"`
	// LLMGatewayFailureSignatures carries the selected Gateway's declared set;
	// absent means the protocol default, exactly as on the Gateway body.
	LLMGatewayFailureSignatures *llmgateway.GatewayFailureSignatures `json:"llmGatewayFailureSignatures,omitempty" strictjson:"nullable"`
	ArtifactAPIURL              string                               `json:"artifactApiUrl" strictjson:"required"`
	Telemetry                   *TelemetrySettings                   `json:"telemetry,omitempty" strictjson:"nullable"`
	HTTPProxy                   *HTTPProxySettings                   `json:"httpProxy,omitempty" strictjson:"nullable"`
	Caido                       *CaidoSettings                       `json:"caido,omitempty" strictjson:"nullable"`
	MCP                         *MCPSettings                         `json:"mcp,omitempty"`
	Interactsh                  *InteractshSettings                  `json:"interactsh,omitempty" strictjson:"nullable"`
	HTTPOriginTarget            *HTTPOriginTargetSettings            `json:"httpOriginTarget,omitempty" strictjson:"nullable"`
	RequestTimeoutSeconds       int                                  `json:"requestTimeoutSeconds" strictjson:"required"`
}

// SecretValues returns the credential values materialized for one allocation.
// Callers use them only at boundaries that must reject or redact plaintext.
func (s RuntimeSettings) SecretValues() []string {
	result := make([]string, 0, 36)
	for _, material := range s.HTTPIdentities {
		for _, value := range material.Fields {
			result = append(result, value.Reveal())
		}
	}
	if s.LLMGatewayToken != nil {
		result = append(result, s.LLMGatewayToken.Reveal())
	}
	if s.Telemetry != nil {
		for _, value := range s.Telemetry.Headers {
			result = append(result, value.Reveal())
		}
	}
	if s.HTTPProxy != nil {
		if s.HTTPProxy.BasicAuth != nil {
			result = append(result,
				s.HTTPProxy.BasicAuth.Username.Reveal(),
				s.HTTPProxy.BasicAuth.Password.Reveal(),
			)
		}
		if s.HTTPProxy.BearerToken != nil {
			result = append(result, s.HTTPProxy.BearerToken.Reveal())
		}
	}
	if s.Caido != nil && s.Caido.BearerToken != nil {
		result = append(result, s.Caido.BearerToken.Reveal())
	}
	if s.MCP != nil {
		result = append(result, s.MCP.Token.Reveal())
	}
	if s.Interactsh != nil && s.Interactsh.Token != nil {
		result = append(result, s.Interactsh.Token.Reveal())
	}
	if s.HTTPOriginTarget != nil {
		if s.HTTPOriginTarget.BasicAuth != nil {
			result = append(result,
				s.HTTPOriginTarget.BasicAuth.Username.Reveal(),
				s.HTTPOriginTarget.BasicAuth.Password.Reveal(),
			)
		}
		if s.HTTPOriginTarget.BearerToken != nil {
			result = append(result, s.HTTPOriginTarget.BearerToken.Reveal())
		}
	}
	return result
}

func (s RuntimeSettings) Validate() error {
	if s.HTTPIdentities != nil && (len(s.HTTPIdentities) < 1 || len(s.HTTPIdentities) > 7) {
		return contracts.Invalidf("engagement identities exceed their bound")
	}
	for id, material := range s.HTTPIdentities {
		if id == "anonymous" || !targetIdentityPattern.MatchString(id) || material.Validate() != nil {
			return contracts.Invalidf("engagement identity material is invalid")
		}
	}
	if s.SourceArchiveLimits != nil {
		if err := s.SourceArchiveLimits.Validate(); err != nil {
			return contracts.Invalidf("runtimeSettings.sourceArchiveLimits: %v", err)
		}
	}
	if s.LLMGatewayURL != "" {
		if _, err := contracts.ParseRuntimeEndpoint("runtimeSettings.llmGatewayUrl", s.LLMGatewayURL); err != nil {
			return err
		}
	} else if s.LLMGatewayToken != nil || s.LLMGatewayFailureSignatures != nil {
		return contracts.Invalidf("LLM token and failure signatures require a Gateway URL")
	}
	if s.LLMGatewayToken != nil && s.LLMGatewayToken.Reveal() == "" {
		return contracts.Invalidf("an unauthenticated Gateway omits llmGatewayToken")
	}
	if s.LLMGatewayToken != nil && !contracts.ValidCredentialFieldValue(s.LLMGatewayToken.Reveal()) {
		return contracts.Invalidf("llmGatewayToken is not an HTTP field value")
	}
	if s.LLMGatewayFailureSignatures != nil {
		if err := s.LLMGatewayFailureSignatures.Validate(); err != nil {
			return err
		}
	}
	if _, err := contracts.ParsePrivateRPCOrigin("runtimeSettings.artifactApiUrl", s.ArtifactAPIURL); err != nil || len(s.ArtifactAPIURL) > 2048 {
		return contracts.Invalidf("runtimeSettings.artifactApiUrl is invalid")
	}
	if s.RequestTimeoutSeconds <= 0 {
		return contracts.Invalidf("runtimeSettings.requestTimeoutSeconds must be positive")
	}
	if s.Telemetry != nil {
		if err := s.Telemetry.Validate(); err != nil {
			return err
		}
	}
	if s.HTTPProxy != nil {
		if err := s.HTTPProxy.Validate(); err != nil {
			return err
		}
	}
	if s.Caido != nil {
		if err := s.Caido.Validate(); err != nil {
			return err
		}
	}
	if s.MCP != nil {
		if err := s.MCP.Validate(); err != nil {
			return err
		}
	}
	if s.Interactsh != nil {
		if err := s.Interactsh.Validate(); err != nil {
			return err
		}
	}
	if s.HTTPOriginTarget != nil {
		if err := s.HTTPOriginTarget.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// HTTPOriginTargetRef is the immutable, non-secret target provenance pinned
// by a Project Run. URL may contain an application path, while Authorization
// is scoped by Runtime to its exact normalized origin.
type HTTPOriginTargetRef struct {
	URL        string                `json:"url"`
	Credential *RuntimeCredentialRef `json:"credential,omitempty"`
}

// JSON members of HTTPOriginTargetRef, RuntimeCredentialRef and
// ResolvedRuntimeConfigProvenance that credential deletion checks read from
// stored Run and allocation snapshots. Renaming a tag must rename its
// constant; internal/persistence pins both.
const (
	CredentialMember            = "credential"
	CredentialIDMember          = "credentialId"
	LLMCredentialMember         = "llmCredential"
	RuntimeCredentialRefsMember = "runtimeCredentialRefs"
)

// Clone returns a copy that shares no credential with t. A nil target stays
// nil.
func (t *HTTPOriginTargetRef) Clone() *HTTPOriginTargetRef {
	if t == nil {
		return nil
	}
	result := *t
	if t.Credential != nil {
		credential := *t.Credential
		result.Credential = &credential
	}
	return &result
}

func (t HTTPOriginTargetRef) Validate() error {
	if _, err := contracts.ParseRuntimeEndpoint("httpOriginTarget.url", t.URL); err != nil {
		return err
	}
	if t.Credential == nil {
		return nil
	}
	if err := t.Credential.Validate(); err != nil {
		return contracts.Invalidf("HTTP origin target credential is invalid")
	}
	if t.Credential.Kind != RuntimeCredentialOriginBasic && t.Credential.Kind != RuntimeCredentialOriginBearer {
		return contracts.Invalidf("HTTP origin target credential kind is invalid")
	}
	return nil
}

// HTTPOriginTargetSettings exists only in the allocation transport. Its
// optional secret members are mutually exclusive and are never persisted.
type HTTPOriginTargetSettings struct {
	URL         string                  `json:"url" strictjson:"required"`
	BasicAuth   *HTTPProxyBasicAuth     `json:"basicAuth,omitempty" strictjson:"nullable"`
	BearerToken *contracts.SecretString `json:"bearerToken,omitempty" strictjson:"nullable"`
}

func (s HTTPOriginTargetSettings) Validate() error {
	if _, err := contracts.ParseRuntimeEndpoint("httpOriginTarget.url", s.URL); err != nil {
		return err
	}
	if s.BasicAuth != nil && s.BearerToken != nil {
		return contracts.Invalidf("HTTP origin target basicAuth and bearerToken are mutually exclusive")
	}
	if s.BasicAuth != nil {
		username, password := s.BasicAuth.Username.Reveal(), s.BasicAuth.Password.Reveal()
		if len(username) < 1 || len(username) > 256 || strings.Contains(username, ":") ||
			len(password) < 1 || len(password) > 8192 {
			return contracts.Invalidf("HTTP origin target basicAuth is outside its size bound")
		}
	}
	if s.BearerToken != nil && !validFieldValue(s.BearerToken.Reveal(), maxBearerTokenBytes) {
		return contracts.Invalidf("HTTP origin target bearerToken is invalid")
	}
	return nil
}

// WorkerExecutionSettings is the in-process secret-bearing value delivered
// only after allocation provenance is durable.
type WorkerExecutionSettings struct {
	SummarizerModelPolicy           *contracts.ResolvedModelPolicy
	CompactorModelPolicy            *contracts.ResolvedModelPolicy
	ModelPolicy                     contracts.ResolvedModelPolicy
	RuntimeSettings                 RuntimeSettings
	ResolvedRuntimeConfigProvenance ResolvedRuntimeConfigProvenance
}

type RuntimeConfigRef struct {
	Name    string `json:"name" strictjson:"required"`
	Version string `json:"version" strictjson:"required"`
	Digest  string `json:"digest" strictjson:"required"`
}

func (r RuntimeConfigRef) Validate() error {
	if len(r.Name) == 0 || len(r.Name) > 63 || !contracts.ValidIdentifier(r.Name) {
		return contracts.Invalidf("RuntimeConfig ref name is invalid")
	}
	if len(r.Version) == 0 || len(r.Version) > 128 {
		return contracts.Invalidf("RuntimeConfig ref version is invalid")
	}
	if err := contracts.ValidateSelector("RuntimeConfig ref", r.Name+"@"+r.Version); err != nil {
		return err
	}
	return contracts.ValidateDigest("RuntimeConfig ref digest", r.Digest)
}

type RuntimeLabelBindingProvenance struct {
	Label           string           `json:"label" strictjson:"required"`
	BindingRevision uint64           `json:"bindingRevision" strictjson:"required"`
	Config          RuntimeConfigRef `json:"config" strictjson:"required"`
}

// RuntimeCredentialRef is the exact reference to one Runtime credential. A
// Runtime credential is create-only, so its ID with its kind names one
// immutable revision; no hash of the secret identifies it (RCF-R184).
type RuntimeCredentialRef struct {
	CredentialID string                `json:"credentialId" strictjson:"required"`
	Kind         RuntimeCredentialKind `json:"kind" strictjson:"required"`
}

// Validate requires a credential ID of the configuration ID grammar and a
// known kind.
func (r RuntimeCredentialRef) Validate() error {
	if !contracts.ValidConfigID(r.CredentialID) {
		return contracts.Invalidf("Runtime credential ref ID is invalid")
	}
	return r.Kind.Validate()
}

type ResolvedRuntimeConfigProvenance struct {
	Default               RuntimeLabelBindingProvenance   `json:"default" strictjson:"required"`
	RunLabels             []RuntimeLabelBindingProvenance `json:"runLabels" strictjson:"required"`
	AgentLabels           []RuntimeLabelBindingProvenance `json:"agentLabels" strictjson:"required"`
	RuntimeAdapters       []RuntimeAdapterRef             `json:"runtimeAdapters" strictjson:"required"`
	LLMGatewayConfig      *llmgateway.LLMGatewayConfigRef `json:"llmGatewayConfig,omitempty" strictjson:"nullable"`
	LLMCredential         *llmgateway.LLMCredentialRef    `json:"llmCredential,omitempty" strictjson:"nullable"`
	RuntimeCredentialRefs []RuntimeCredentialRef          `json:"runtimeCredentialRefs" strictjson:"required"`
}

func (p ResolvedRuntimeConfigProvenance) Validate() error {
	if p.Default.Label != DefaultRuntimeLabel || p.Default.BindingRevision == 0 {
		return contracts.Invalidf("provenance default binding is invalid")
	}
	if err := p.Default.Config.Validate(); err != nil {
		return err
	}
	if err := validateProvenanceBindings("runLabels", p.RunLabels); err != nil {
		return err
	}
	if err := validateProvenanceBindings("agentLabels", p.AgentLabels); err != nil {
		return err
	}
	if err := ValidateRuntimeAdapterRefs(p.RuntimeAdapters); err != nil {
		return err
	}
	if p.LLMGatewayConfig != nil {
		if err := p.LLMGatewayConfig.ValidateRef(); err != nil {
			return err
		}
	}
	if p.LLMCredential != nil {
		if p.LLMGatewayConfig == nil {
			return contracts.Invalidf("LLM credential provenance requires a Gateway config ref")
		}
		if err := p.LLMCredential.Validate(); err != nil {
			return err
		}
	}
	if p.RuntimeCredentialRefs == nil || len(p.RuntimeCredentialRefs) > 64 {
		return contracts.Invalidf("Runtime credential provenance refs must be a non-null bounded array")
	}
	previous := ""
	for _, ref := range p.RuntimeCredentialRefs {
		if err := ref.Validate(); err != nil {
			return err
		}
		key := string(ref.Kind) + "\x00" + ref.CredentialID
		if key <= previous {
			return contracts.Invalidf("Runtime credential provenance refs must be sorted and unique")
		}
		previous = key
	}
	return nil
}
