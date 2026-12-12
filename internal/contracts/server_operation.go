package contracts

// Registered Server operation identities are shared by configuration and
// operation composition. Their implementations live outside this contract.
const (
	ArtifactCopyOperation        = "artifact-copy@1"
	MemorySnapshotOperation      = "memory-snapshot@1"
	PublishFindingsOperation     = "publish-findings@1"
	SitemapOpenAPIJoinOperation  = "sitemap-openapi-join@1"
	SitemapApplyOpenAPIOperation = "sitemap-apply-openapi@1"
	OpenAPIPrepareWorkOperation  = "openapi-prepare-work@1"
	OpenAPIDiff                  = "openapi-diff@1"
	SourceDiff                   = "source-diff@1"
	AuditReportDiff              = "audit-report-diff@1"
	ArtifactManifest             = "artifact-manifest@1"
	ArtifactTextDiff             = "artifact-text-diff@1"
	DocumentCompose              = "document-compose@1"
	MaterialSetMerge             = "material-set-merge@1"
	ArtifactArchive              = "artifact-archive@1"
	WorkspaceOverlayMerge        = "workspace-overlay-merge@1"
	AnalysisProvenanceCheck      = "analysis-provenance-check@1"
)

const OverlayMediaType = "application/vnd.contractor.workspace-overlay+json"

// A nil Inputs map accepts named slots, at least one of which is required.
// Otherwise each value marks a mandatory slot (false allows optional binding).
type TransformShape struct {
	Inputs  map[string]bool
	Outputs map[string]string
}

// ArtifactTransforms defines the argument-free operations. The result media
// declarations drive both config validation and transactional publication.
func ArtifactTransforms() map[string]TransformShape {
	pair := map[string]bool{"before": true, "after": true}
	baseline := map[string]bool{"before": false, "after": true}
	comparison := map[string]string{"diff": "application/json", "report": "text/markdown"}
	return map[string]TransformShape{
		OpenAPIDiff:             {baseline, comparison},
		SourceDiff:              {pair, map[string]string{"diff": "application/json", "patch": "text/x-diff"}},
		AuditReportDiff:         {pair, comparison},
		ArtifactManifest:        {nil, map[string]string{"manifest": "application/json"}},
		ArtifactTextDiff:        {baseline, map[string]string{"patch": "text/x-diff"}},
		DocumentCompose:         {nil, map[string]string{"document": "text/markdown"}},
		MaterialSetMerge:        {map[string]bool{"left": true, "right": true}, map[string]string{"materials": "application/json"}},
		ArtifactArchive:         {nil, map[string]string{"archive": "application/zip"}},
		WorkspaceOverlayMerge:   {map[string]bool{"source": true, "left": true, "right": true}, map[string]string{"state": OverlayMediaType}},
		AnalysisProvenanceCheck: {map[string]bool{"source": true, "dependency_report": true, "project_report": true, "manifest": false}, map[string]string{"provenance": "application/json"}},
	}
}
