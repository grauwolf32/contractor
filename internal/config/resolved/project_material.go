package resolved

import (
	"fmt"
	"strings"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// IsProjectMaterial reads a validated Workflow output. The zero value (including
// a missing declaration) grants no publication or adoption authority.
func (s ArtifactSlot) IsProjectMaterial() bool {
	return s.ProjectMaterial != nil && *s.ProjectMaterial
}

// Exact copies and Workflow aliases share the source's restrictions. Traverse
// each binding and each edge once, including copies through outputs/<slot>.
// A transformation that creates new content owns its own result roles.
func validateProjectMaterials(w ResolvedWorkflow) error {
	for _, slot := range w.Inputs {
		if slot.ProjectMaterial != nil {
			return fmt.Errorf("Workflow inputs cannot declare projectMaterial")
		}
	}
	private := map[ArtifactBinding]bool{}
	var pending []ArtifactBinding
	restrict := func(b ArtifactBinding) {
		if !private[b] {
			private[b] = true
			pending = append(pending, b)
		}
	}
	aliases := map[ArtifactBinding][]ArtifactBinding{}
	link := func(a, b ArtifactBinding) {
		aliases[a] = append(aliases[a], b)
		aliases[b] = append(aliases[b], a)
		for _, binding := range []ArtifactBinding{a, b} {
			if binding.Namespace == "outputs" {
				if !w.Outputs[binding.Name].IsProjectMaterial() {
					restrict(binding)
				}
			} else if binding.Namespace == "inputs" {
				if slot, ok := w.Inputs[binding.Name]; !ok || slot.MaterialSet || slot.SourceScope != "" {
					restrict(binding)
				}
			} else if artifactpolicy.IsPurposeReservedNamespace(binding.Namespace) ||
				artifactpolicy.IsModelHiddenBinding(binding.Namespace, binding.Name) || strings.HasPrefix(binding.Name, "tool-invocation.") {
				restrict(binding)
			}
		}
	}
	for _, stage := range w.Stages {
		if ws := stage.Context.Workspace; ws != nil {
			if ws.Export != nil {
				for _, a := range stage.Agents {
					restrict(ArtifactBinding{a.Namespace, ws.Export.State})
					restrict(ArtifactBinding{a.Namespace, ws.Export.Diff})
				}
			}
			if ws.State != nil {
				state := stage.Context.Artifacts[ws.State.Artifact]
				restrict(ArtifactBinding{state.Namespace, state.Name})
			}
		}
		for name, result := range stage.Result.Artifacts {
			if result.From == nil {
				continue
			}
			if stage.Operation != nil {
				switch stage.Operation.Ref {
				case contracts.ArtifactCopyOperation:
					source := stage.Context.Artifacts["source"]
					link(ArtifactBinding{source.Namespace, source.Name}, *result.From)
				case contracts.MemorySnapshotOperation, contracts.SitemapApplyOpenAPIOperation,
					contracts.OpenAPIPrepareWorkOperation, contracts.DocumentApply, contracts.WorkspaceOverlayMerge,
					contracts.ArtifactManifest, contracts.MaterialSetMerge, contracts.AnalysisProvenanceCheck,
					contracts.ResearchSelect, contracts.ResearchObserve, contracts.ResearchPrepare, contracts.ResearchFrontier:
					restrict(*result.From)
				}
			}
			if stage.ResultGate != nil && stage.ResultGate.Artifact == name {
				restrict(*result.From)
			}
		}
		for output, name := range stage.WorkflowOutputs {
			dst := ArtifactBinding{"outputs", output}
			result := stage.Result.Artifacts[name]
			ws := stage.Context.Workspace
			if result.From == nil || ws != nil && ws.Export != nil && (ws.Export.State == name || ws.Export.Diff == name) {
				restrict(dst)
				continue
			}
			link(*result.From, dst)
		}
	}
	for i := 0; i < len(pending); i++ {
		b := pending[i]
		if b.Namespace == "outputs" && w.Outputs[b.Name].IsProjectMaterial() {
			return fmt.Errorf("Workflow output %q cannot declare projectMaterial for a private result or conflicting alias", b.Name)
		}
		for _, other := range aliases[b] {
			restrict(other)
		}
	}
	return nil
}
