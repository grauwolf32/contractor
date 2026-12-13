package runstoretest

import (
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
)

// WorkerRuntimeConfiguration provides the synthetic Worker allocation used by
// both check and Project claim tests.
func WorkerRuntimeConfiguration() *runstore.AllocationRuntimeConfiguration {
	gateway := llmgateway.LLMGatewayConfigRef{
		GatewayID: "local-litellm", Version: "1", Digest: "sha256:" + strings.Repeat("b", 64),
	}
	return &runstore.AllocationRuntimeConfiguration{
		ModelPolicy: contracts.ModelPolicyRef{
			PolicyID: "worker", Version: "1", Digest: "sha256:" + strings.Repeat("c", 64),
		},
		Origins: runtimeconfig.ResolvedRuntimeConfigOrigins{
			LLMGateway: &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerWorkflow},
		},
		Provenance: runtimesettings.ResolvedRuntimeConfigProvenance{
			Default: runtimesettings.RuntimeLabelBindingProvenance{
				Label: "default", BindingRevision: 1,
				Config: runtimesettings.RuntimeConfigRef{
					Name: runtimeconfig.BuiltInName, Version: runtimeconfig.BuiltInVersion,
					Digest: runtimeconfig.BuiltInDigest,
				},
			},
			RunLabels:       []runtimesettings.RuntimeLabelBindingProvenance{},
			AgentLabels:     []runtimesettings.RuntimeLabelBindingProvenance{},
			RuntimeAdapters: []runtimesettings.RuntimeAdapterRef{}, LLMGatewayConfig: &gateway,
			RuntimeCredentialRefs: []runtimesettings.RuntimeCredentialRef{},
		},
	}
}
