package runtimeconfig

import (
	"context"
	"encoding/json"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// PatchSummary describes local configuration, never remote readiness.
type PatchSummary struct {
	State       string `json:"state"`
	ValueDigest string `json:"valueDigest,omitempty"`
}

// ConfigSummary contains no connection details. OtherSections names merge units
// changed by the same profile so choosing an MCP connection cannot hide them.
type ConfigSummary struct {
	MCP           PatchSummary `json:"mcp"`
	OtherSections []string     `json:"otherSections"`
}

type BindingView struct {
	Binding
	Summary ConfigSummary
}

// Summarize uses the normalized atomic value used by MergeSameLayer, including
// credential reference and default budgets, independently of document identity.
func Summarize(spec Spec) ConfigSummary {
	result := ConfigSummary{MCP: PatchSummary{State: "absent"}, OtherSections: []string{}}
	patch := spec.Worker.MCP
	if patch.Present {
		result.MCP.State = "clear"
		if !patch.Clear {
			// MCPConfig has only finite, non-secret scalar fields.
			value, _ := json.Marshal(patch.Value)
			result.MCP = PatchSummary{State: "configured", ValueDigest: contentdigest.Bytes(value)}
		}
	}
	for _, section := range []struct {
		path    string
		present bool
	}{
		{"planner.telemetry", spec.Planner.Telemetry.Present},
		{"worker.caido", spec.Worker.Caido.Present},
		{"worker.httpProxy", spec.Worker.HTTPProxy.Present},
		{"worker.interactsh", spec.Worker.Interactsh.Present},
		{"worker.llmGateway.credential", spec.Worker.LLMGateway.Credential.Present},
		{"worker.llmGateway.gateway", spec.Worker.LLMGateway.Gateway.Present},
		{"worker.telemetry", spec.Worker.Telemetry.Present},
	} {
		if section.present {
			result.OtherSections = append(result.OtherSections, section.path)
		}
	}
	return result
}

// ListBindingViews reads a bounded binding page and then its exact immutable
// versions in one batch. A concurrent rebind cannot mix revisions and summaries.
func (r *Repository) ListBindingViews(ctx context.Context, after string, limit int) ([]BindingView, error) {
	bindings, err := r.ListBindings(ctx, after, limit)
	if err != nil {
		return nil, err
	}
	versions, err := r.versionsOfBindings(ctx, bindings)
	if err != nil {
		return nil, err
	}
	result := make([]BindingView, len(bindings))
	for i, binding := range bindings {
		result[i] = BindingView{Binding: binding, Summary: Summarize(versions[binding.Ref].Spec)}
	}
	return result, nil
}

func (r *Repository) GetBindingView(ctx context.Context, label string) (BindingView, error) {
	binding, err := r.GetBinding(ctx, label)
	if err != nil {
		return BindingView{}, err
	}
	version, err := r.GetVersionByRef(ctx, binding.Ref)
	if err != nil {
		return BindingView{}, err
	}
	return BindingView{Binding: binding, Summary: Summarize(version.Spec)}, nil
}
