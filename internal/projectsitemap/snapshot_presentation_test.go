package projectsitemap

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

// The browser fixture must round-trip through the stored snapshot shape,
// including the original map revision and a retained file descriptor.
func TestSharedSitemapContextPresentation(t *testing.T) {
	data := contractstest.ReadFile(t, "api", "testdata", "project-sitemap-context.json")
	var fixture struct {
		MediaType string           `json:"mediaType"`
		Snapshot  snapshotDocument `json:"snapshot"`
	}
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	snapshot := fixture.Snapshot
	source := mapRef()
	source.Revision = &snapshot.Selection.Revision
	if fixture.MediaType != SnapshotMediaType || snapshot.Schema != snapshotSchema || !source.SameExact(snapshot.Source) {
		t.Fatal("wrong snapshot format or source revision")
	}
	if err := validateDocument(snapshot.Document); err != nil {
		t.Fatal(err)
	}
	if len(snapshot.Inputs) != 1 || snapshot.Inputs[0].Validate() != nil {
		t.Fatal("expected one exact file reference")
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, data); err != nil {
		t.Fatal(err)
	}
	encoded, err := json.Marshal(fixture)
	if err != nil || !bytes.Equal(encoded, compact.Bytes()) {
		t.Fatalf("snapshot fixture differs from stored JSON: %v", err)
	}
}
