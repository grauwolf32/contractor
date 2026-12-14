package sarif

import (
	"encoding/json"

	"github.com/grauwolf32/contractor/internal/findingexport"
)

// ResultCount reads the original response from the exact published SARIF.
// Snapshot identity pins the pair independently of the current grouping policy
// or renderer. Decoding only the counters and array length avoids retaining
// copies of potentially large result objects.
func ResultCount(data []byte, snapshot findingexport.Snapshot, digest string) (int, error) {
	var doc struct {
		Runs []struct {
			Properties struct {
				Contractor struct {
					AuditID        string `json:"audit_id"`
					SnapshotAt     string `json:"snapshot_at"`
					SnapshotDigest string `json:"snapshot_digest"`
					RequestDigest  string `json:"request_digest"`
					SelectedCount  *int   `json:"selected_count"`
					ResultCount    *int   `json:"result_count"`
				} `json:"contractor"`
			} `json:"properties"`
			Results []struct{} `json:"results"`
		} `json:"runs"`
	}
	if len(data) > findingexport.MaxBytes || json.Unmarshal(data, &doc) != nil || len(doc.Runs) != 1 {
		return 0, findingexport.ErrInvalid
	}
	run := doc.Runs[0]
	c := run.Properties.Contractor
	if c.AuditID != snapshot.AuditID || c.SnapshotAt != snapshot.SnapshotAt ||
		c.SnapshotDigest != digest || c.RequestDigest != snapshot.RequestDigest ||
		c.SelectedCount == nil || *c.SelectedCount != len(snapshot.Results) ||
		run.Results == nil || len(run.Results) > len(snapshot.Results) ||
		c.ResultCount == nil || *c.ResultCount != len(run.Results) {
		return 0, findingexport.ErrInvalid
	}
	return len(run.Results), nil
}
