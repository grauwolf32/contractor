package postgres

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedAssistantMaterialKinds(t *testing.T) {
	raw := contractstest.ReadFile(t, "api", "testdata", "material-kind-order.json")
	var cases []struct {
		Kind string
		Rank int
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	seen := make(map[int]bool)
	for _, c := range cases {
		if c.Rank < 0 || c.Rank >= len(directoryKinds) || directoryKinds[c.Rank] != c.Kind {
			t.Fatalf("unrecognized category %q at rank %d", c.Kind, c.Rank)
		}
		seen[c.Rank] = true
	}
	if len(seen) != len(directoryKinds) {
		t.Fatal("material category not covered by UI fixture")
	}
}
