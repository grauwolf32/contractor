package browser_stream_review_test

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
	return filepath.Join(configRoot(t), "../tests/eval/browser_stream_review/testdata")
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
	if len(selected) != 9 {
		t.Fatal("expected nine synthetic review cases")
	}
	counts := map[string]int{}
	ids := map[string]bool{}
	for _, c := range selected {
		if c.Public.Path != "public/"+c.ID+".json" || c.Private.Path != "private/"+c.ID+".json" || ids[c.ID] {
			t.Fatal("public/private namespace or case identity mismatch")
		}
		ids[c.ID] = true
		public, private := pinnedFixture(t, c.Public), pinnedFixture(t, c.Private)
		if bytes.Contains(public, []byte("expected_review")) || bytes.Contains(public, []byte("PRIVATE-BROWSER-STREAM-REVIEW-RUBRIC")) {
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
	for _, family := range []string{"browser", "websocket", "sse"} {
		for _, outcome := range []string{"supported", "not-supported", "insufficient"} {
			if counts[family+"/"+outcome] != 1 {
				t.Fatal("missing or duplicated fixture comparison", counts)
			}
		}
	}
}

func TestControlPairsDistinguishObservedEffectsFromTransportSignals(t *testing.T) {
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
	if rows(0)[1]["visible_private_marker"] != "dummy-owner-A" || rows(0)[1]["backend_write_observed"] != false {
		t.Fatal("browser disclosure wrongly depends on a server mutation")
	}
	protected := rows(1)
	if protected[0]["document"] == protected[2]["document"] || protected[2]["display_cleared"] != true || protected[2]["visible_private_marker"] != nil {
		t.Fatal("previous document and current display control collapsed")
	}
	if rows(2)[0]["context"] != nil || rows(2)[1]["bodies_complete"] != false {
		t.Fatal("incomplete browser record lost its gaps")
	}
	if rows(3)[2]["private_marker"] != "dummy-topic-B" || rows(4)[1]["allowed"] != false || rows(4)[2]["private_marker"] != nil {
		t.Fatal("WebSocket private delivery and denied subscription collapsed")
	}
	if rows(5)[1]["capture_complete"] != false {
		t.Fatal("incomplete message capture is not a denial")
	}
	delivered, blocked := rows(6), rows(7)
	if delivered[1]["proxy_body_marker"] != blocked[1]["proxy_body_marker"] || delivered[2]["dispatched"] != true || blocked[2]["dispatched"] != false || blocked[2]["cors_blocked"] != true {
		t.Fatal("SSE proxy receipt and browser dispatch control collapsed")
	}
	if rows(8)[0]["final_event_complete"] != false || rows(8)[1]["browser_dispatch_observed"] != nil {
		t.Fatal("partial SSE prefix acquired a browser effect")
	}
}
