package contracts

import (
	"slices"
	"strings"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
)

// Reserve a handle with a longest supported extension before members are known.
var workspaceSetMemberSuffix = "/material-" + strings.Repeat("0", 64) + ".json"

// A file may live below the source root. The actual archive and imported tree
// are checked for collisions during preparation, before any tool is created.
func ValidateWorkspaceFileTargets(files, sets []string) error {
	if len(files) > MaxWorkspaceFiles || len(sets) > MaxSelectedMaterials {
		return Invalidf("too many workspace files")
	}
	for _, target := range sets {
		if validateWorkspaceTarget(target+workspaceSetMemberSuffix) != nil {
			return Invalidf("workspace set target must allow a generated material filename")
		}
	}
	paths := slices.Concat(files, sets)
	for i, path := range paths {
		if path == "" || validateWorkspaceTarget(path) != nil {
			return Invalidf("invalid workspace file target")
		}
		for _, previous := range paths[:i] {
			if path == previous || strings.HasPrefix(path, previous+"/") || strings.HasPrefix(previous, path+"/") {
				return Invalidf("workspace file targets must be unique and non-overlapping")
			}
		}
	}
	return nil
}

// ValidateMaterials is shared by Workflow validation and private allocation
// validation. Compare Run bindings regardless of alias or revision.
func (t ResolvedAgentTemplate) ValidateMaterials(namespace string, document *PreparedDocument, refs []ArtifactRef, outputs []string) error {
	if t.Runtime != (WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}) ||
		t.SandboxProfile != (SandboxProfileRef{SandboxProfileID: "local-workdir", Version: "1"}) {
		return Invalidf("workspace materials require a local-workdir ADK Worker")
	}
	var saves, diagram, report, progress bool
	for _, selection := range t.Toolsets {
		role := selection.Ref.ToolsetID + "@" + selection.Ref.Version
		switch role {
		case "filesystem@1":
			saves = slices.Contains(selection.Tools, "save_file")
		case "workspace-changes@1":
		case "openapi@1":
			progress = slices.Contains(selection.Tools, "finish_openapi_pass")
			if document == nil || document.Toolset != role || slices.Contains(selection.Tools, "read_openapi_document") {
				return Invalidf("incompatible OpenAPI material tools")
			}
		case "likec4@1":
			progress = slices.Contains(selection.Tools, "finish_likec4_pass")
			if document == nil || document.Toolset != role || slices.Contains(selection.Tools, "write_likec4") {
				return Invalidf("incompatible LikeC4 material tools")
			}
			diagram = slices.Contains(selection.Tools, "append_likec4") || slices.Contains(selection.Tools, "replace_likec4")
		case "text-artifacts@1":
			if !slices.Equal(selection.Tools, []string{"write_report"}) {
				return Invalidf("only write_report is permitted")
			}
			report = true
		default:
			return Invalidf("toolset %s is incompatible with workspace materials", role)
		}
	}
	if t.AuthorsOpenAPI() != (document.Target() == "openapi") || diagram != (document.Target() == "architecture") || saves != (len(outputs) > 0) {
		return Invalidf("material outputs and authoring tools must agree")
	}
	seen := map[[2]string]bool{}
	if document != nil {
		if document.Scope != "" && (!progress || (document.Scope != "reminder" && document.Scope != "groups")) {
			return Invalidf("invalid document scope or missing incremental check")
		}
		seen[[2]string{namespace, document.Target()}] = true
	}
	if progress {
		seen[[2]string{namespace, "progress"}] = true
	}
	if report {
		seen[[2]string{namespace, "report"}] = true
	}
	for _, name := range outputs {
		if ValidateArtifactName(name) != nil {
			return Invalidf("invalid material output")
		}
		refs = append(refs, ArtifactRef{Namespace: namespace, Name: name})
	}
	for _, ref := range refs {
		key := [2]string{ref.Namespace, ref.Name}
		if seen[key] || artifactpolicy.IsModelHiddenBinding(ref.Namespace, ref.Name) {
			return Invalidf("workspace materials require distinct permitted bindings")
		}
		seen[key] = true
	}
	return nil
}
