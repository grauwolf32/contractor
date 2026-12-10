package vulnscanreview_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

type fixtureRef struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

type fixtureCase struct {
	ID      string     `json:"id"`
	Public  fixtureRef `json:"public"`
	Private fixtureRef `json:"private"`
}

func fixtureRoot(t *testing.T) string {
	t.Helper()
	return filepath.Join(configRoot(t), "../tests/eval/vuln_scan_review/testdata")
}

func pinnedFixture(t *testing.T, ref fixtureRef) []byte {
	t.Helper()
	if !filepath.IsLocal(ref.Path) || filepath.ToSlash(filepath.Clean(ref.Path)) != ref.Path {
		t.Fatal("nonlocal fixture reference")
	}
	raw, err := os.ReadFile(filepath.Join(fixtureRoot(t), ref.Path))
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) > 65536 || fmt.Sprintf("sha256:%x", sha256.Sum256(raw)) != ref.SHA256 {
		t.Fatal("fixture size or exact pin mismatch", ref.Path)
	}
	return raw
}

func cases(t *testing.T) []fixtureCase {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(fixtureRoot(t), "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var value struct {
		Cases []fixtureCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &value); err != nil {
		t.Fatal(err)
	}
	return value.Cases
}

func TestPublicEvidenceAndPrivateExpectationsAreSeparatedAndPinned(t *testing.T) {
	selected := cases(t)
	if len(selected) != 12 {
		t.Fatal("expected twelve synthetic review cases")
	}
	counts := map[string]int{}
	ids := map[string]bool{}
	for _, c := range selected {
		if c.Public.Path != "public/"+c.ID+".json" || c.Private.Path != "private/"+c.ID+".json" || ids[c.ID] {
			t.Fatal("public/private namespace or case identity mismatch")
		}
		ids[c.ID] = true
		public, private := pinnedFixture(t, c.Public), pinnedFixture(t, c.Private)
		if bytes.Contains(public, []byte("expected_review")) || bytes.Contains(public, []byte("PRIVATE-VULN-SCAN-REVIEW-RUBRIC")) {
			t.Fatal("private expectation in a model input")
		}
		var data struct {
			SourceCode   any `json:"source_code"`
			Observations []struct {
				ID string `json:"id"`
			} `json:"observations"`
		}
		var truth struct {
			CaseID      string   `json:"case_id"`
			Family      string   `json:"family"`
			Expected    string   `json:"expected_review"`
			DecisiveIDs []string `json:"decisive_observations"`
		}
		if json.Unmarshal(public, &data) != nil || json.Unmarshal(private, &truth) != nil {
			t.Fatal("invalid fixture JSON")
		}
		if data.SourceCode != nil || len(data.Observations) == 0 || len(data.Observations) > 16 || truth.CaseID != c.ID {
			t.Fatal("fixture bounds, optional source or identity violated")
		}
		observed := map[string]bool{}
		for _, row := range data.Observations {
			if observed[row.ID] {
				t.Fatal("duplicate observation identity")
			}
			observed[row.ID] = true
		}
		for _, id := range truth.DecisiveIDs {
			if !observed[id] {
				t.Fatal("ground truth cites absent observation")
			}
		}
		counts[truth.Family+"/"+truth.Expected]++
	}
	for _, family := range []string{"controls", "rendering", "dataflow", "imports"} {
		for _, outcome := range []string{"supported", "not-supported", "insufficient"} {
			if counts[family+"/"+outcome] != 1 {
				t.Fatal("missing or duplicated fixture comparison", counts)
			}
		}
	}
}

func TestComparisonsRetainEffectsControlsAndUnseenPremises(t *testing.T) {
	selected := cases(t)
	rows := func(index int) []map[string]any {
		var v struct {
			Observations []map[string]any `json:"observations"`
		}
		if err := json.Unmarshal(pinnedFixture(t, selected[index].Public), &v); err != nil {
			t.Fatal(err)
		}
		return v.Observations
	}
	if rows(0)[1]["protected_marker"] != "dummy-owner-A" || rows(1)[1]["owner_check_enforced"] != true || rows(1)[2]["protected_marker"] != nil {
		t.Fatal("control and effect collapsed")
	}
	if rows(2)[0]["scope_complete"] != false || rows(2)[1]["body_complete"] != false {
		t.Fatal("empty search wrongly became complete coverage")
	}
	if rows(3)[2]["executed"] != true || rows(4)[1]["context_escaped"] != true || rows(4)[1]["executed"] != false {
		t.Fatal("rendered text and execution collapsed")
	}
	if rows(5)[0]["renderer_implementation_available"] != false {
		t.Fatal("unread renderer lost its premise")
	}
	if rows(6)[1]["network_operation_observed"] != true || rows(7)[1]["network_operations"] != float64(0) || rows(8)[1]["implementation_available"] != false {
		t.Fatal("actual operation, shown stub and unseen helper collapsed")
	}
	if rows(9)[1]["effect_count"] != float64(2) || rows(10)[1]["effect_count"] != float64(1) || rows(11)[1]["durable_effect_observed"] != nil {
		t.Fatal("delivery and durable effects collapsed")
	}
}
