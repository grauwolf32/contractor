package contracts

import "slices"

// OpenAPIDocument requests preparation of the builder's openapi binding.
// A nil projection leaves document selection to explicit loads (validators).
type OpenAPIDocument struct {
	Seed *ArtifactRef `json:"seed,omitempty"`
}

func (d *OpenAPIDocument) Clone() *OpenAPIDocument {
	if d == nil {
		return nil
	}
	result := &OpenAPIDocument{}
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

func (d *OpenAPIDocument) Validate(template ResolvedAgentTemplate, workspace *AllocationWorkspaceSpec, namespace string) error {
	if workspace != nil && workspace.Files != nil {
		if err := template.ValidateMaterialTools(d != nil); err != nil {
			return err
		}
		var refs []ArtifactRef
		for _, source := range workspace.Sources {
			refs = append(refs, source.Artifact)
		}
		for _, file := range *workspace.Files {
			if file.Artifact != nil {
				refs = append(refs, *file.Artifact)
			}
		}
		if workspace.State != nil {
			refs = append(refs, workspace.State.Artifact)
		}
		if d != nil && d.Seed != nil {
			refs = append(refs, *d.Seed)
		}
		if err := ValidateMaterialBindings(namespace, d != nil, refs); err != nil {
			return err
		}
	}
	if d == nil {
		return nil
	}
	if workspace == nil || !template.AuthorsOpenAPI() {
		return Invalidf("openapiDocument requires an OpenAPI path author with a workspace")
	}
	if d.Seed != nil {
		return d.Seed.ValidateExact()
	}
	return nil
}
