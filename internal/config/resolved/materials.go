package resolved

import (
	"fmt"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// UsesMaterials selects explicit Stage access even for a document-only builder.
func (c StageContext) UsesMaterials() bool {
	return c.Documents != nil || c.Workspace != nil && c.Workspace.Files != nil
}

func validateStageMaterials(stage ResolvedStage) error {
	c := stage.Context
	if !c.UsesMaterials() {
		return nil
	}
	w := c.Workspace
	if w == nil || stage.Planner.Selector() != PassthroughPlanner || len(stage.Agents) != 1 || stage.Operation != nil {
		return fmt.Errorf("workspace materials require a passthrough Worker with a workspace")
	}
	if len(w.Sources) == 0 || len(w.Sources) > 32 || w.Files != nil && len(w.Files) == 0 {
		return fmt.Errorf("invalid workspace material sources or files")
	}
	var aliases, paths []string
	for _, s := range w.Sources {
		if !c.Artifacts[s.Artifact].Required {
			return fmt.Errorf("workspace materials require pinned sources")
		}
		aliases = append(aliases, s.Artifact)
	}
	if w.State != nil {
		aliases = append(aliases, w.State.Artifact)
	}
	for _, f := range w.Files {
		aliases = append(aliases, f.Artifact)
		paths = append(paths, f.Target)
	}
	if err := contracts.ValidateWorkspaceFileTargets(paths); err != nil {
		return err
	}
	if c.Documents != nil {
		if len(c.Documents) != 1 || c.Documents[0].Toolset != "openapi@1" || c.Documents[0].Target != "openapi" {
			return fmt.Errorf("context.documents requires one openapi@1 document targeting openapi")
		}
		aliases = append(aliases, c.Documents[0].Artifact)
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
		if err := agent.Template.ValidateMaterialTools(c.Documents != nil); err != nil {
			return err
		}
		if err := contracts.ValidateMaterialBindings(agent.Namespace, c.Documents != nil, refs); err != nil {
			return err
		}
	}
	return nil
}
