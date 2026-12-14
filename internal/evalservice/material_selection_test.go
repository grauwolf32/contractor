package evalservice

import (
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/evaldomain"
)

func TestMaterialSelectionEligibility(t *testing.T) {
	for _, tc := range []struct {
		name                 string
		set                  bool
		accepts, media, want string
	}{
		{"mixed set", true, "*/*", "application/json", "eligible"},
		{"Markdown set", true, "text/markdown", "application/json", "eligible"},
		{"wrong descriptor type", true, "text/markdown", "text/markdown", "unsupported"},
		{"wildcard file", false, "*/*", "application/json", "eligible"},
		{"wrong file", false, "text/markdown", "application/json", "unsupported"},
		{"typed file", false, "text/markdown", "text/markdown", "eligible"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			workflow := resolved.ResolvedWorkflow{Inputs: map[string]resolved.ArtifactSlot{"selection": {Required: true, MaterialSet: tc.set, MediaTypes: []string{tc.accepts}}}}
			c := evaldomain.Case{Inputs: map[string]evaldomain.Artifact{"input": {MediaType: tc.media, Scope: "project"}}}
			v := evaldomain.Variant{Kind: "workflow", InputMapping: map[string]string{"input": "selection"}}
			if got := caseEligibility(c, v, BindingSnapshot{Workflow: &workflow}, nil); got.State != tc.want {
				t.Fatalf("%s, want %s", got.State, tc.want)
			}
		})
	}
}
