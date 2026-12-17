package e2e

import (
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

// Resolve both selections with the same committed lock. A reused identity,
// missing dependency or changed historical closure must fail the real loader.
func TestRetiredCatalogVersionsAreFixtureOnly(t *testing.T) {
	const root = "../../configs"
	managed := filepath.Join(t.TempDir(), "empty")
	current, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	full, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, root), managed)
	if err != nil {
		t.Fatal(err)
	}
	workflows, profiles := current.Workflows(), current.AuditProfiles()
	if n := len(full.Workflows()) - len(workflows); n != 69 {
		t.Fatalf("historical Workflow count = %d, want 69", n)
	}
	if n := len(full.AuditProfiles()) - len(profiles); n != 42 {
		t.Fatalf("historical AuditProfile count = %d, want 42", n)
	}
	// Only the explicitly retired families may disappear completely.
	names := map[string]bool{}
	for _, w := range workflows {
		names[w.Ref.Name] = true
	}
	for _, w := range full.Workflows() {
		if !names[w.Ref.Name] && w.Ref.Name != "podman-python-check" && w.Ref.Name != "audit-asvs-source-verification" {
			t.Errorf("removed entire Workflow family %q", w.Ref.Name)
		}
	}
	names = map[string]bool{}
	for _, p := range profiles {
		names[p.Ref.Name] = true
	}
	for _, p := range full.AuditProfiles() {
		if !names[p.Ref.Name] && p.Ref.Name != "owasp-asvs-5-0-l1-source-pilot" {
			t.Errorf("removed entire AuditProfile family %q", p.Ref.Name)
		}
	}
	for _, ref := range []string{"owasp-asvs-5-0-l1-source-review@7", "openapi-operation-observe@3", "research-cycle@2", "hypothesis-source-cycle@5"} {
		if _, err := current.AuditProfile(ref); err != nil {
			t.Errorf("missing required profile %s: %v", ref, err)
		}
	}
	const pilot = "owasp-asvs-5-0-l1-source-pilot@7"
	if _, err := current.AuditProfile(pilot); err == nil {
		t.Errorf("retired profile %s still selectable", pilot)
	}
	if _, err := full.AuditProfile(pilot); err != nil {
		t.Errorf("missing historical profile %s: %v", pilot, err)
	}
	for _, ref := range []string{
		"podman-python-check@1", "audit-asvs-source-verification@7",
		"openapi-with-groups@1", "openapi-with-reminder@1", "likec4-with-groups@1", "likec4-with-reminder@1",
	} {
		if _, err := current.Workflow(ref); err == nil {
			t.Errorf("retired Workflow %s still selectable", ref)
		}
		if _, err := full.Workflow(ref); err != nil {
			t.Errorf("missing historical Workflow %s: %v", ref, err)
		}
	}
	for _, ref := range []string{
		"audit-openapi-operation-observe@3", "audit-standard-source-review@7",
		"openapi-with-groups@2", "openapi-with-reminder@2", "likec4-with-groups@2", "likec4-with-reminder@2",
		"audit-hypothesis-generation@1", "audit-openapi-nuclei-scan@1",
		"audit-hypothesis-source-generation@2", "audit-hypothesis-source-generation@3",
		"audit-source-check@4", "audit-source-check@5", "audit-source-check@9", "source-openapi-prepare-work@2",
		"sitemap-openapi-apply@2",
		"research-simple@4", "research-simple@5", "research-adaptive@4", "research-adaptive@5", "research-cycle@2",
		"source-findings-review@1", "document-merge@2", "likec4-from-workspace@5", "openapi-from-workspace@5",
	} {
		if _, err := current.Workflow(ref); err != nil {
			t.Errorf("missing required Workflow %s: %v", ref, err)
		}
	}
	for _, ref := range []string{"audit-report-diff@1", "audit-report-diff@2", "document-merge@1",
		"research-predict@1", "research-predict@2", "research-compare@1", "research-compare@2", "research-cycle@1",
		"research-simple@1", "research-simple@2", "research-simple@3", "research-adaptive@1", "research-adaptive@2", "research-adaptive@3",
		"sitemap-openapi-reconcile@1", "sitemap-openapi-reconcile@2",
		"sitemap-openapi-apply@1",
		"document-compose@1", "document-compose@2", "document-compose-materials@1",
		"artifact-archive@3", "analysis-provenance-check@1", "likec4-from-analysis@3", "likec4-from-analysis@4", "openapi-from-analysis@3", "openapi-from-analysis@4",
	} {
		if _, err := current.Workflow(ref); err == nil {
			t.Errorf("retired Workflow %s still selectable", ref)
		}
	}
	if _, err := current.Workflow("openapi-from-workspace@1"); err == nil {
		t.Error("removed Workflow still selectable")
	}
	if _, err := current.AuditProfile("source-checklist@3"); err == nil {
		t.Error("removed profile still selectable")
	}
}

// Keep the reviewed release inventory in a test. The Server resolves only
// the declarations in each exact Workflow, including managed Workflows.
func TestCatalogProjectMaterials(t *testing.T) {
	catalog, _, err := configload.LoadUnionReadOnly("../../configs", filepath.Join(t.TempDir(), "empty"))
	if err != nil {
		t.Fatal(err)
	}
	expected := map[string]struct {
		base      string
		materials []string
	}{
		"artifact-archive@4":                   {"", []string{"archive"}},
		"document-compose-materials@2":         {"", []string{"document"}},
		"document-merge-json@1":                {"", []string{"merged_document", "merge_patch"}},
		"document-merge@4":                     {"", []string{"merged_document", "merge_patch"}},
		"document-rebase@3":                    {"", []string{"rebased_document", "rebase_patch"}},
		"artifact-archive@2":                   {"artifact-archive@1", []string{"archive"}},
		"artifact-copy@2":                      {"artifact-copy@1", []string{"result"}},
		"artifact-text-diff@2":                 {"artifact-text-diff@1", []string{"patch"}},
		"document-compose@3":                   {"", []string{"document"}},
		"document-merge@3":                     {"document-merge@2", []string{"merged_document", "merge_patch"}},
		"document-rebase@2":                    {"document-rebase@1", []string{"rebased_document", "rebase_patch"}},
		"findings-review@8":                    {"findings-review@7", []string{"report"}},
		"frontend-route-map@2":                 {"frontend-route-map@1", []string{"route-map"}},
		"likec4-from-analysis@5":               {"", []string{"likec4", "likec4_change_patch", "likec4_validation_report"}},
		"likec4-from-materials@2":              {"likec4-from-materials@1", []string{"architecture", "revised"}},
		"likec4-from-workspace@9":              {"", []string{"likec4", "draft_likec4"}},
		"likec4-from-workspace@10":             {"", []string{"likec4", "draft_likec4"}},
		"likec4-with-groups@2":                 {"", []string{"likec4", "draft_likec4"}},
		"likec4-with-reminder@2":               {"", []string{"likec4", "draft_likec4"}},
		"likec4-from-workspace-streamline@5":   {"likec4-from-workspace-streamline@4", []string{"analysis_manifest", "dependency_report", "project_report", "likec4", "likec4_change_patch", "likec4_validation_report"}},
		"likec4-from-workspace@7":              {"likec4-from-workspace@5", []string{"analysis_manifest", "dependency_report", "project_report", "likec4", "likec4_change_patch", "likec4_validation_report"}},
		"likec4-from-workspace@8":              {"likec4-from-workspace@6", []string{"likec4", "likec4_change_patch", "likec4_validation_report"}},
		"openapi-diff@2":                       {"openapi-diff@1", []string{"diff", "report"}},
		"openapi-from-analysis@5":              {"", []string{"openapi", "openapi_change_diff", "openapi_change_report", "openapi_validation_report"}},
		"openapi-from-materials@2":             {"openapi-from-materials@1", []string{"openapi"}},
		"openapi-from-workspace@10":            {"", []string{"openapi", "draft_openapi"}},
		"openapi-from-workspace@11":            {"", []string{"openapi", "draft_openapi"}},
		"openapi-with-groups@2":                {"", []string{"openapi", "draft_openapi"}},
		"openapi-with-reminder@2":              {"", []string{"openapi", "draft_openapi"}},
		"openapi-from-workspace-streamline@5":  {"openapi-from-workspace-streamline@4", []string{"analysis_manifest", "dependency_report", "project_report", "openapi", "openapi_change_diff", "openapi_change_report", "openapi_validation_report"}},
		"openapi-from-workspace@8":             {"openapi-from-workspace@5", []string{"analysis_manifest", "dependency_report", "project_report", "openapi", "openapi_change_diff", "openapi_change_report", "openapi_validation_report"}},
		"openapi-from-workspace@9":             {"openapi-from-workspace@7", []string{"openapi", "openapi_change_diff", "openapi_change_report", "openapi_validation_report"}},
		"patch-diff-research@2":                {"patch-diff-research@1", []string{"report"}},
		"project-discovery@2":                  {"project-discovery@1", []string{"project_report"}},
		"project-facts-extract@6":              {"project-facts-extract@5", []string{"report"}},
		"project-findings-review@6":            {"project-findings-review@5", []string{"report"}},
		"research-compare@3":                   {"", []string{"comparison"}},
		"research-predict@3":                   {"", []string{"tree"}},
		"security-analysis@7":                  {"security-analysis@6", []string{"security_report"}},
		"semgrep-source-review@2":              {"semgrep-source-review@1", []string{"report"}},
		"sitemap-openapi-reconcile@3":          {"", []string{"sitemap_comparison", "sitemap"}},
		"source-diff@2":                        {"source-diff@1", []string{"diff", "patch"}},
		"source-findings-review@4":             {"source-findings-review@3", []string{"report"}},
		"source-openapi-prepare-work@4":        {"source-openapi-prepare-work@3", []string{"openapi", "openapi_validation_report"}},
		"taint-trace-from-workspace-compact@4": {"taint-trace-from-workspace-compact@3", []string{"taint_report"}},
		"taint-trace-from-workspace@4":         {"taint-trace-from-workspace@3", []string{"taint_report"}},
		"vulnerability-chain-proposals@2":      {"vulnerability-chain-proposals@1", []string{"report"}},
	}
	for _, workflow := range catalog.Workflows() {
		ref := workflow.Ref.Name + "@" + workflow.Ref.Version
		release, changed := expected[ref]
		for name, slot := range workflow.Outputs {
			if slot.IsProjectMaterial() != slices.Contains(release.materials, name) {
				t.Errorf("%s output %s: unexpected projectMaterial declaration", ref, name)
			}
			slot.ProjectMaterial = nil
			workflow.Outputs[name] = slot
		}
		if !changed {
			continue
		}
		for _, name := range release.materials {
			if _, ok := workflow.Outputs[name]; !ok {
				t.Errorf("%s missing project output %s", ref, name)
			}
		}
		delete(expected, ref)
		// Checked pipelines introduce stages in addition to material eligibility.
		if release.base == "" {
			continue
		}
		base, err := catalog.Workflow(release.base)
		if err != nil {
			t.Fatal(err)
		}
		workflow.Ref = base.Ref
		if !reflect.DeepEqual(workflow, base) {
			t.Errorf("%s changes more than publication eligibility relative to %s", ref, release.base)
		}
	}
	for ref := range expected {
		t.Errorf("missing required Workflow %s", ref)
	}
	for _, ref := range []string{"project-discovery@1", "project-discovery@2"} {
		profile, err := catalog.AuditProfile(ref)
		if err != nil {
			t.Fatal(err)
		}
		if profile.Program.Workflows["overview"].Ref != ref ||
			profile.Workflows["overview"].Outputs["project_report"].IsProjectMaterial() != (ref == "project-discovery@2") {
			t.Errorf("%s must pin its matching Workflow and material policy", ref)
		}
	}
}
