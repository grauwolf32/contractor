package contracts

import (
	"strings"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
)

// A file may live below the source root. The actual archive and imported tree
// are checked for collisions during preparation, before any tool is created.
func ValidateWorkspaceFileTargets(paths []string) error {
	if len(paths) > MaxWorkspaceFiles {
		return Invalidf("too many workspace files")
	}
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

// ValidateMaterialTools closes all model-visible artifact routes by construction.
// Keep this small profile in sync with the private Runtime allocation validator.
func (t ResolvedAgentTemplate) ValidateMaterialTools(document bool) error {
	if t.Runtime != (WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}) ||
		t.SandboxProfile != (SandboxProfileRef{SandboxProfileID: "local-workdir", Version: "1"}) {
		return Invalidf("workspace materials require a local-workdir ADK Worker")
	}
	if document != t.AuthorsOpenAPI() {
		return Invalidf("OpenAPI path author and document declaration must agree")
	}
	for _, selection := range t.Toolsets {
		for _, tool := range selection.Tools {
			switch selection.Ref.ToolsetID + "@" + selection.Ref.Version {
			case "filesystem@1", "workspace-changes@1":
				continue
			case "openapi@1":
				if document && tool != "read_openapi_document" {
					continue
				}
			case "text-artifacts@1":
				if tool == "write_report" {
					continue
				}
			}
			return Invalidf("tool %s is incompatible with workspace materials", tool)
		}
	}
	return nil
}

// ValidateMaterialBindings compares Run bindings, independent of aliases or
// revisions. A private target must never also be provided as readable input.
func ValidateMaterialBindings(namespace string, document bool, refs []ArtifactRef) error {
	seen := make(map[[2]string]bool, len(refs))
	for _, ref := range refs {
		key := [2]string{ref.Namespace, ref.Name}
		if seen[key] || artifactpolicy.IsModelHiddenBinding(ref.Namespace, ref.Name) ||
			(ref.Namespace == namespace && ((document && ref.Name == "openapi") || ref.Name == "report")) {
			return Invalidf("workspace materials require distinct permitted bindings")
		}
		seen[key] = true
	}
	return nil
}
