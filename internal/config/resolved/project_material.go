package resolved

import (
	"fmt"
	"slices"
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
	// Check manifest consumers once all producers are known. A report role
	// must always identify the same required, independently selected result.
	reports := map[string]ArtifactBinding{}
	type manifestSource struct {
		binding ArtifactBinding
		inputs  map[string]ContextArtifact
	}
	var manifests []manifestSource
	for stageName, stage := range w.Stages {
		if len(stage.Context.Documents) == 1 && stage.Context.Documents[0].ProjectOutput != "" {
			if err := validateDocumentPublication(w, stageName, stage); err != nil {
				return err
			}
			link(*stage.Result.Artifacts["document"].From, ArtifactBinding{"outputs", stage.Context.Documents[0].ProjectOutput})
		}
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
				case contracts.ArtifactManifest:
					manifests = append(manifests, manifestSource{*result.From, stage.Context.Artifacts})
				case contracts.MemorySnapshotOperation, contracts.SitemapApplyOperation,
					contracts.OpenAPIPrepareWorkOperation, contracts.DocumentApply, contracts.WorkspaceOverlayMerge,
					contracts.MaterialSetMerge,
					contracts.ManifestCheck, contracts.DocumentValidate,
					contracts.ParameterToArtifact, contracts.ApplyActionResult, contracts.SelectAction, contracts.SelectQuestion, contracts.SelectCheck,
					contracts.RecordObservation, contracts.ResolveObservations, contracts.RankCandidates,
					contracts.RegistrySnapshot:
					restrict(*result.From)
				case contracts.EvaluateRules:
					// Only the typed table is a Project material.
					if !stage.Context.Artifacts["vocabulary"].Required {
						restrict(*result.From)
					}
				}
			}
			if (stage.ResultGate != nil && stage.ResultGate.Artifact == name) ||
				(stage.ActionGate != nil && stage.ActionGate.Artifact == name) {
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
			if name == "dependency_report" || name == "project_report" {
				binding := *result.From
				if previous, ok := reports[name]; ok && previous != binding ||
					!result.Required || !w.Outputs[output].Required || !w.Outputs[output].IsProjectMaterial() {
					binding = ArtifactBinding{}
				}
				reports[name] = binding
			}
		}
	}
	for _, manifest := range manifests {
		if !portableAnalysisInputs(w.Inputs, manifest.inputs, reports) {
			restrict(manifest.binding)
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

// analysis-provenance-check consumes these three exact contents after Run
// purge. It compares digests, types and sizes without dereferencing the
// manifest's original Run refs. A document build log has no such consumer.
func portableAnalysisInputs(inputs map[string]ArtifactSlot, selection map[string]ContextArtifact, reports map[string]ArtifactBinding) bool {
	source := selection["source"]
	slot := inputs[source.Name]
	if len(selection) != 3 || source.Namespace != "inputs" || !source.Required || !slot.Required || slot.MaterialSet || slot.SourceScope != "" {
		return false
	}
	if reports["dependency_report"] == reports["project_report"] {
		return false
	}
	for _, role := range []string{"dependency_report", "project_report"} {
		binding := reports[role]
		if binding == (ArtifactBinding{}) || selection[role] != (ContextArtifact{Namespace: binding.Namespace, Name: binding.Name, Required: true}) {
			return false
		}
	}
	return true
}

// Only the initial Project input grants authority. A later pass may read a
// Run-local successor but cannot redirect the write to a second document.
func validateDocumentPublication(w ResolvedWorkflow, name string, stage ResolvedStage) error {
	d := stage.Context.Documents[0]
	entry := w.Stages[w.EntryStage].Context
	if len(entry.Documents) != 1 || entry.Documents[0].ProjectOutput != d.ProjectOutput || entry.Documents[0].Toolset != d.Toolset {
		return fmt.Errorf("document projectOutput requires a matching entry document")
	}
	seed := entry.Artifacts[entry.Documents[0].Artifact]
	slot, ok := w.Inputs[seed.Name]
	if seed.Namespace != "inputs" || !ok || slot.SourceScope != "" || slot.MaterialSet {
		return fmt.Errorf("document projectOutput requires a Project input")
	}
	if prior := stage.Context.Artifacts[d.Artifact]; name != w.EntryStage && (prior.Namespace == "inputs" || !prior.Required) {
		return fmt.Errorf("document projectOutput must continue from a required previous result")
	}
	output := w.Outputs[d.ProjectOutput]
	doc, progress := stage.Result.Artifacts["document"], stage.Result.Artifacts["progress"]
	if !output.IsProjectMaterial() || !output.Primary || !doc.Required || doc.From == nil || doc.From.Name != d.Target ||
		!progress.Required || progress.From == nil || progress.From.Name != "progress" || progress.From.Namespace != doc.From.Namespace ||
		!slices.Equal(progress.MediaTypes, []string{"application/json"}) || !slices.Equal(doc.MediaTypes, output.MediaTypes) {
		return fmt.Errorf("document projectOutput requires a checked document and a matching primary Project material")
	}
	for _, a := range stage.Agents {
		if a.Namespace != doc.From.Namespace {
			return fmt.Errorf("document projectOutput requires the producing Worker namespace")
		}
	}
	return nil
}
