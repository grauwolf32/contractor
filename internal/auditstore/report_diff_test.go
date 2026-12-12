package auditstore

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestCompareExportsRetainsLimitationsAndRejectsBadCounts(t *testing.T) {
	r := exportedReport{
		Schema: ReportSchema, ProjectID: "project", AuditID: "first", Profile: ProfileIdentity{"test", "1", "sha256:" + strings.Repeat("a", 64)},
		Limits:   Limits{MaxRounds: 1, BatchSize: 1, MaxItemsPerRound: 1, MaxItemsTotal: 1, MaxSubmittedRuns: 1, MaxItemRunAttempts: 1, MaxEvidenceBytes: 1024},
		Baseline: map[string]json.RawMessage{"revision": json.RawMessage("1")}, Limitations: []string{"earlier"},
		Tasks: []json.RawMessage{}, Executions: []map[string]json.RawMessage{}, Findings: map[string][]json.RawMessage{},
	}
	for _, section := range ReportSections() {
		r.Findings[section] = []json.RawMessage{}
	}
	r.Generated.Revision = 1
	r.Generated.Updated = time.Unix(1, 0).UTC()
	encode := func() []byte {
		body, err := json.Marshal(r)
		if err != nil {
			t.Fatal(err)
		}
		return body
	}
	before := encode()
	r.AuditID = "second"
	r.Baseline["revision"] = json.RawMessage("2")
	r.Limitations = []string{"later"}
	raw, _, err := CompareReports(t.Context(), before, encode())
	if err != nil || !bytes.Contains(raw, []byte(`"sameBaselineAndProfile":false`)) || !bytes.Contains(raw, []byte(`"limitationsChanged":true`)) {
		t.Fatalf("%s %v", raw, err)
	}
	r.Progress.Gaps = 1
	if _, _, err := CompareReports(t.Context(), before, encode()); err == nil {
		t.Fatal("accepted inaccurate progress")
	}
	r.Progress.Gaps = 0
	r.ProjectID = "different"
	if _, _, err := CompareReports(t.Context(), before, encode()); err == nil {
		t.Fatal("compared across projects")
	}
}
