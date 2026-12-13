package contracts

import "slices"

// PreparedDocument requests preparation of the builder's fixed document binding.
// A nil projection leaves document selection to explicit loads (validators).
type PreparedDocument struct {
	Toolset string       `json:"toolset" strictjson:"required"`
	Seed    *ArtifactRef `json:"seed,omitempty"`
}

func (d *PreparedDocument) Clone() *PreparedDocument {
	if d == nil {
		return nil
	}
	result := &PreparedDocument{Toolset: d.Toolset}
	if d.Seed != nil {
		seed := d.Seed.Clone()
		result.Seed = &seed
	}
	return result
}

func (t ResolvedAgentTemplate) AuthorsOpenAPI() bool {
	if t.Runtime != (WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}) {
		return false
	}
	for _, s := range t.Toolsets {
		if s.Ref == (ToolsetRef{ToolsetID: "openapi", Version: "1"}) {
			return slices.Contains(s.Tools, "upsert_openapi_path") || slices.Contains(s.Tools, "upsert_openapi_paths")
		}
	}
	return false
}

// Target is fixed by the toolset, never by model arguments.
func (d *PreparedDocument) Target() string {
	if d != nil {
		switch d.Toolset {
		case "openapi@1":
			return "openapi"
		case "likec4@1":
			return "architecture"
		}
	}
	return ""
}

func (d *PreparedDocument) Validate(template ResolvedAgentTemplate, workspace *AllocationWorkspaceSpec, namespace string) error {
	if d != nil {
		if workspace == nil || d.Target() == "" || (d.Toolset == "openapi@1" && !template.AuthorsOpenAPI()) || (d.Toolset == "likec4@1" && workspace.Files == nil) {
			return Invalidf("preparedDocument requires a matching document author and workspace")
		}
		if d.Seed != nil {
			if err := d.Seed.ValidateExact(); err != nil {
				return err
			}
		}
	}
	if workspace == nil || workspace.Files == nil {
		for _, selection := range template.Toolsets {
			if selection.Ref.ToolsetID == "filesystem" && slices.Contains(selection.Tools, "save_file") {
				return Invalidf("save_file requires an editable material")
			}
		}
		return nil
	}
	var refs []ArtifactRef
	var outputs []string
	for _, source := range workspace.Sources {
		refs = append(refs, source.Artifact)
	}
	for _, set := range workspace.Sets {
		if set.Artifact != nil {
			refs = append(refs, *set.Artifact)
		}
	}
	for _, file := range *workspace.Files {
		if file.Artifact != nil {
			refs = append(refs, *file.Artifact)
		}
		if file.Output != "" {
			outputs = append(outputs, file.Output)
		}
	}
	if workspace.State != nil {
		refs = append(refs, workspace.State.Artifact)
	}
	if d != nil && d.Seed != nil {
		refs = append(refs, *d.Seed)
	}
	return template.ValidateMaterials(namespace, d, refs, outputs)
}
