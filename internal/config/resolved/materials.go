package resolved

import (
	"fmt"
	"slices"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func (d *WorkspaceDocument) UnmarshalJSON(data []byte) error {
	type plain WorkspaceDocument
	var value plain
	fields, err := contracts.DecodeStrictObject(data, &value)
	if err != nil {
		return err
	}
	if fields["projectOutput"] != nil && value.ProjectOutput == "" {
		return fmt.Errorf("projectOutput requires a nonempty output name")
	}
	*d = WorkspaceDocument(value)
	return nil
}

func (f *WorkspaceFile) UnmarshalJSON(data []byte) error {
	type plain WorkspaceFile
	var value plain
	fields, err := contracts.DecodeStrictObject(data, &value)
	if err != nil {
		return err
	}
	if fields["output"] != nil && value.Output == "" {
		return fmt.Errorf("omit output for a read-only workspace file")
	}
	*f = WorkspaceFile(value)
	return nil
}

// UsesMaterials selects explicit Stage access even for a document-only builder.
func (c StageContext) UsesMaterials() bool {
	return c.Documents != nil || c.Workspace != nil && (c.Workspace.Files != nil || c.Workspace.Sets != nil)
}

// ValidateWorkspaceSetCounts checks the per-workspace path limit separately
// from the Run-wide limit on distinct source materials.
func (w *ResolvedWorkflow) ValidateWorkspaceSetCounts(counts map[string]int) error {
	if len(counts) == 0 {
		return nil
	}
	for _, stage := range w.Stages {
		workspace := stage.Context.Workspace
		if workspace == nil {
			continue
		}
		mounted := 0
		for _, set := range workspace.Sets {
			slot := stage.Context.Artifacts[set.Artifact].Name
			mounted += counts[slot]
			if mounted > contracts.MaxSelectedMaterials {
				return fmt.Errorf("workspace sets exceed %d mounted members", contracts.MaxSelectedMaterials)
			}
		}
	}
	return nil
}

func validateStageMaterials(stage ResolvedStage) error {
	for _, slot := range stage.Result.Artifacts {
		if slot.ProjectMaterial != nil {
			return fmt.Errorf("Stage results cannot declare projectMaterial")
		}
	}
	c := stage.Context
	if !c.UsesMaterials() {
		for _, a := range stage.Agents {
			for _, sel := range a.Template.Toolsets {
				if sel.Ref.ToolsetID == "filesystem" && slices.Contains(sel.Tools, "save_file") {
					return fmt.Errorf("save_file requires a declared editable material")
				}
			}
		}
		return nil
	}
	w := c.Workspace
	if w == nil || stage.Planner.Selector() != PassthroughPlanner || len(stage.Agents) != 1 || stage.Operation != nil {
		return fmt.Errorf("workspace materials require a passthrough Worker with a workspace")
	}
	if len(w.Sources) == 0 && len(w.Files) == 0 && len(w.Sets) == 0 || len(w.Sources) > 32 ||
		w.Files != nil && (len(w.Files) == 0 || len(w.Files) > contracts.MaxWorkspaceFiles) ||
		w.Sets != nil && (len(w.Sets) == 0 || len(w.Sets) > contracts.MaxSelectedMaterials) {
		return fmt.Errorf("invalid workspace material sources or files")
	}
	var aliases, files, sets, outputs []string
	for _, s := range w.Sources {
		if !c.Artifacts[s.Artifact].Required {
			return fmt.Errorf("workspace materials require pinned sources")
		}
		aliases = append(aliases, s.Artifact)
	}
	if w.State != nil {
		aliases = append(aliases, w.State.Artifact)
	}
	for _, set := range w.Sets {
		if c.Artifacts[set.Artifact].Namespace != "inputs" {
			return fmt.Errorf("workspace set requires a Workflow materialSet input")
		}
		aliases = append(aliases, set.Artifact)
		sets = append(sets, set.Target)
	}
	for _, f := range w.Files {
		if f.Output != "" {
			slot := stage.Result.Artifacts[f.Output]
			if !c.Artifacts[f.Artifact].Required || slot.From == nil || slot.From.Name != f.Output {
				return fmt.Errorf("editable files require a required input and a matching Stage result binding")
			}
			outputs = append(outputs, f.Output)
		}
		aliases = append(aliases, f.Artifact)
		files = append(files, f.Target)
	}
	if err := contracts.ValidateWorkspaceFileTargets(files, sets); err != nil {
		return err
	}
	var document *contracts.PreparedDocument
	if c.Documents != nil {
		if len(c.Documents) != 1 {
			return fmt.Errorf("context.documents requires one document")
		}
		d := c.Documents[0]
		document = &contracts.PreparedDocument{Toolset: d.Toolset, Scope: d.Scope}
		if d.Scope != "" && len(c.Workspace.Sources) != 1 {
			return fmt.Errorf("document scope requires exactly one source")
		}
		if d.Progress != "" {
			progress, ok := c.Artifacts[d.Progress]
			if d.Scope == "" || !ok || !progress.Required || progress.Namespace == "inputs" || !c.Artifacts[d.Artifact].Required {
				return fmt.Errorf("document progress requires a scoped document and required prior results")
			}
			aliases = append(aliases, d.Progress)
		}
		if document.Target() == "" || d.Target != document.Target() {
			return fmt.Errorf("invalid prepared document role or target")
		}
		aliases = append(aliases, d.Artifact)
	}
	refs := make([]contracts.ArtifactRef, 0, len(aliases))
	for _, alias := range aliases {
		input, ok := c.Artifacts[alias]
		if !ok || alias == "" {
			return fmt.Errorf("unknown workspace material alias %q", alias)
		}
		refs = append(refs, contracts.ArtifactRef{Namespace: input.Namespace, Name: input.Name})
	}
	for _, agent := range stage.Agents {
		for _, name := range outputs {
			if stage.Result.Artifacts[name].From.Namespace != agent.Namespace {
				return fmt.Errorf("editable output must belong to this Worker")
			}
		}
		return agent.Template.ValidateMaterials(agent.Namespace, document, refs, outputs)
	}
	return nil
}
