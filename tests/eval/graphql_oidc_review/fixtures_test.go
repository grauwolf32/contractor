package graphql_oidc_review_test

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
	return filepath.Join(configRoot(t), "../tests/eval/graphql_oidc_review/testdata")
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
		if bytes.Contains(public, []byte("expected_review")) || bytes.Contains(public, []byte("PRIVATE-GRAPHQL-OIDC-REVIEW-RUBRIC")) {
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
	for _, family := range []string{"graphql", "oidc-binding", "account-linking"} {
		for _, outcome := range []string{"supported", "not-supported", "insufficient"} {
			if counts[family+"/"+outcome] != 1 {
				t.Fatal("missing or duplicated fixture comparison", counts)
			}
		}
	}
}

func TestComparisonsRetainDecisiveEffectsAndIncompleteRecords(t *testing.T) {
	selected := cases(t)
	load := func(index int) map[string]any {
		var v map[string]any
		if err := json.Unmarshal(pinnedFixture(t, selected[index].Public), &v); err != nil {
			t.Fatal(err)
		}
		return v
	}
	observations := func(index int) []any { return load(index)["observations"].([]any) }
	field := func(index int) any {
		response := observations(index)[1].(map[string]any)
		return response["data"].(map[string]any)["entry"].(map[string]any)["value"]
	}
	if field(0) != "dummy-owned-B" || field(1) != nil {
		t.Fatal("GraphQL protected field/control collapsed")
	}
	if observations(2)[1].(map[string]any)["body_complete"] != false {
		t.Fatal("incomplete GraphQL record lost its gap")
	}
	for i, accepted := range map[int]bool{3: true, 4: false} {
		rows := observations(i)
		if rows[1].(map[string]any)["accepted"] != accepted || rows[2].(map[string]any)["authenticated"] != accepted {
			t.Fatal("OIDC verifier/session outcomes collapsed")
		}
	}
	if observations(5)[0].(map[string]any)["kind"] != "unverified-redacted-claim-summary" {
		t.Fatal("unverified OIDC claims lost their evidence level")
	}
	if observations(6)[2].(map[string]any)["committed"] != true || observations(7)[2].(map[string]any)["committed"] != false {
		t.Fatal("account-link commit/denial collapsed")
	}
	if len(observations(8)) != 2 || observations(8)[1].(map[string]any)["kind"] != "callback-display" {
		t.Fatal("incomplete linking record acquired an invented stored effect")
	}
}
