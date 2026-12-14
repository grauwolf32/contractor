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
	DocumentComposeMaterials     = "document-compose@2"
	DocumentCompose              = "document-compose@1"
	JSONMerge                    = "json-merge@1"
	DocumentMerge                = "document-merge@1"
	DocumentMergeReview          = "document-merge@2"
	DocumentRebase               = "document-rebase@1"
	DocumentApply                = "document-apply@1"
	MaterialSetMerge             = "material-set-merge@1"
	ArtifactManifestCheck        = "artifact-manifest-check@1"
	DocumentValidate             = "document-validate@1"
	ArtifactArchive              = "artifact-archive@1"
	WorkspaceOverlayMerge        = "workspace-overlay-merge@1"
	ResearchInput                = "research-input@1"
	ResearchInputParameter       = "collected"
	ResearchNext                 = "research-next@1"
	ResearchUpdate               = "research-update@1"
	ResearchSelect               = "research-select@1"
	ResearchObserve              = "research-observe@1"
	ResearchRegistry             = "research-registry@1"
	ResearchPredict              = "research-predict@1"
	ResearchCompare              = "research-compare@1"
	ResearchForecast             = "research-forecast@1"
	ResearchPrepare              = "research-prepare@1"
	ResearchFrontier             = "research-frontier@1"
	AnalysisProvenanceCheck      = "analysis-provenance-check@1"
)

// ValidResearchStrategy lists deterministic selectors over a fixed pool.
func ValidResearchStrategy(name string) bool {
	switch name {
	case "explore_verify", "discrimination", "falsification", "adaptive":
		return true
	}
	return false
}

const OverlayMediaType = "application/vnd.contractor.workspace-overlay+json"

// DocumentMergeMediaTypes lists the types preserved by a three-way text merge.
func DocumentMergeMediaTypes() []string {
	return []string{"text/markdown", "text/plain", "text/vnd.likec4", "application/yaml", "application/json"}
}

// A nil Inputs map accepts named slots, at least one of which is required.
// An empty non-nil map forbids artifact inputs.
// Otherwise each value marks a mandatory slot (false allows optional binding).
type TransformShape struct {
	Inputs  map[string]bool
	Outputs map[string][]string
}

// ArtifactTransforms defines the registered artifact transformations. The result media
// declarations drive both config validation and transactional publication.
func ArtifactTransforms() map[string]TransformShape {
	pair := map[string]bool{"before": true, "after": true}
	baseline := map[string]bool{"before": false, "after": true}
	merge := map[string]bool{"base": true, "left": true, "right": true}
	comparison := map[string][]string{"diff": {"application/json"}, "report": {"text/markdown"}}
	return map[string]TransformShape{
		JSONMerge: {
			Inputs:  merge,
			Outputs: map[string][]string{"document": {"application/json"}},
		},
		DocumentMerge: {
			Inputs:  merge,
			Outputs: map[string][]string{"document": DocumentMergeMediaTypes()},
		},
		DocumentMergeReview: {
			Inputs:  merge,
			Outputs: map[string][]string{"document": DocumentMergeMediaTypes(), "report": {"application/json"}},
		},
		DocumentRebase: {
			Inputs:  map[string]bool{"current": true},
			Outputs: map[string][]string{"document": DocumentMergeMediaTypes(), "report": {"application/json"}},
		},
		DocumentApply: {
			Inputs:  map[string]bool{"current": true},
			Outputs: map[string][]string{"report": {"application/json"}},
		},
		DocumentComposeMaterials: {map[string]bool{"materials": true}, map[string][]string{"document": {"text/markdown"}}},
		OpenAPIDiff:              {baseline, comparison},
		SourceDiff:               {pair, map[string][]string{"diff": {"application/json"}, "patch": {"text/x-diff"}}},
		AuditReportDiff:          {pair, comparison},
		ArtifactManifest:         {nil, map[string][]string{"manifest": {"application/json"}}},
		ArtifactTextDiff:         {baseline, map[string][]string{"patch": {"text/x-diff"}}},
		DocumentCompose:          {nil, map[string][]string{"document": {"text/markdown"}}},
		MaterialSetMerge:         {map[string]bool{"left": true, "right": true}, map[string][]string{"materials": {"application/json"}}},
		ArtifactManifestCheck:    {nil, map[string][]string{"report": {"application/json"}}},
		DocumentValidate:         {map[string]bool{"document": true}, map[string][]string{"report": {"application/json"}}},
		ArtifactArchive:          {nil, map[string][]string{"archive": {"application/zip"}}},
		WorkspaceOverlayMerge:    {map[string]bool{"source": true, "left": true, "right": true}, map[string][]string{"state": {OverlayMediaType}}},
		ResearchRegistry:         {map[string]bool{"selection": true}, map[string][]string{"registry": {"application/json"}}},
		ResearchPredict:          {map[string]bool{"registry": true, "vocabulary": true, "rules": true, "menu": true}, map[string][]string{"tree": {"application/json"}}},
		ResearchCompare:          {map[string]bool{"tree": true, "selection": true}, map[string][]string{"comparison": {"application/json"}}},
		ResearchForecast:         {map[string]bool{"registry": true, "rules": true, "menu": true}, map[string][]string{"tree": {"application/json"}}},
		ResearchPrepare:          {map[string]bool{"tree": true, "selection": true}, map[string][]string{"facts": {"application/json"}, "evidence": {"application/json"}}},
		ResearchFrontier:         {map[string]bool{"tree": true, "facts": true, "evidence": true}, map[string][]string{"frontier": {"application/json"}}},
		ResearchInput:            {map[string]bool{}, map[string][]string{ResearchInputParameter: {"application/json"}}},
		ResearchUpdate:           {map[string]bool{"state": true, "source": true, "decision": false, "result": false, "tree": false, "selection": false, "comparison": false}, map[string][]string{"state": {"application/json"}}},
		ResearchNext:             {map[string]bool{"state": true, "source": true}, map[string][]string{"decision": {"application/json"}}},
		ResearchSelect:           {map[string]bool{"proposals": true}, map[string][]string{"decision": {"application/json"}}},
		ResearchObserve:          {map[string]bool{"proposals": true, "decision": true, "measurement": true}, map[string][]string{"proposals": {"application/json"}}},
		AnalysisProvenanceCheck:  {map[string]bool{"source": true, "dependency_report": true, "project_report": true, "manifest": false}, map[string][]string{"provenance": {"application/json"}}},
	}
}
