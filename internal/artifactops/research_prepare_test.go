package artifactops

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func TestResearchPrepare(t *testing.T) {
	tree := frontierFixture(t, "tree")
	reading := func(id string, v int) []byte {
		return []byte(fmt.Sprintf(`{"schema":"contractor.research.reading.v1","treeDigest":%q,"id":%q,"observed":%d}`, contentdigest.Bytes(tree), id, v))
	}
	fact, a, b := reading("member_low", 0), reading("ordinary_at", 0), reading("ordinary_over", 0)
	out, err := PrepareResearch(tree, [][]byte{fact, a}, [][]byte{b, a, b})
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"facts", "evidence"} {
		var expected bytes.Buffer
		if err := json.Compact(&expected, frontierFixture(t, name)); err != nil || !bytes.Equal(out[name], expected.Bytes()) {
			t.Fatalf("%s %s %v", name, out[name], err)
		}
	}
	actual, err := ResearchFrontier(tree, out["facts"], out["evidence"])
	want, e := ResearchFrontier(tree, frontierFixture(t, "facts"), frontierFixture(t, "evidence"))
	if err != nil || e != nil || !bytes.Equal(actual, want) {
		t.Fatalf("ranking changed: %s %v %v", actual, err, e)
	}
	duplicate := slices.Repeat([][]byte{a}, MaxTreeQuestions)
	many, err := PrepareResearch(tree, nil, duplicate)
	if err != nil || bytes.Count(many["evidence"], []byte("ordinary_at")) != 1 {
		t.Fatalf("duplicate limit: %s %v", many, err)
	}
	for _, tc := range []struct {
		name            string
		facts, evidence [][]byte
	}{
		{"excess", [][]byte{fact}, duplicate},
		{"crossed", nil, [][]byte{fact}},
		{"unknown", [][]byte{reading("unknown", 1)}, nil},
		{"contradiction", [][]byte{a}, [][]byte{reading("ordinary_at", 1)}},
		{"unbound", [][]byte{bytes.Replace(fact, []byte("sha256:"), []byte("sha255:"), 1)}, nil},
		{"nonbinary", nil, [][]byte{reading("ordinary_over", 2)}},
		{"prose", [][]byte{[]byte("the order received one bonus")}, nil},
		{"missing", [][]byte{bytes.Replace(fact, []byte(`,"observed":0`), nil, 1)}, nil},
		{"duplicate-key", nil, [][]byte{bytes.Replace(a, []byte(`"observed":0`), []byte(`"observed":0,"observed":1`), 1)}},
		{"null", nil, [][]byte{bytes.Replace(a, []byte(`"observed":0`), []byte(`"observed":null`), 1)}},
		{"size", nil, [][]byte{append(slices.Clone(a), bytes.Repeat([]byte(" "), MaxResearchBytes)...)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if result, err := PrepareResearch(tree, tc.facts, tc.evidence); err == nil || result != nil {
				t.Fatal("invalid selection accepted")
			}
		})
	}
	if _, err := PrepareResearch(append(slices.Clone(tree), ' '), [][]byte{fact}, nil); err == nil {
		t.Fatal("old tree accepted")
	}
	if _, err := PrepareResearch(bytes.Replace(tree, []byte(`"width": 4`), []byte(`"width": 5`), 1), nil, nil); err == nil {
		t.Fatal("invalid tree accepted")
	}
}

func TestResearchPrepareRepeatedZero(t *testing.T) {
	values := map[string]any{}
	if !recordReading[any](values, "key", false) || !recordReading[any](values, "key", false) || recordReading[any](values, "key", int32(0)) || values["key"] != false {
		t.Fatal("changed the type or value of a frozen answer")
	}
	binary := map[string]int{}
	if !recordReading(binary, "key", 0) || recordReading(binary, "key", 1) || len(binary) != 1 || binary["key"] != 0 {
		t.Fatal("negative reading lost")
	}
}
