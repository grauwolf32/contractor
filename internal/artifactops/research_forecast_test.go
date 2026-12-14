package artifactops

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func TestSharedResearchForecast(t *testing.T) {
	read := func(name string) []byte {
		return contractstest.ReadFile(t, "api", "testdata", "research-forecast", name+".json")
	}
	snap, rules, menu := read("registry"), read("rules"), read("menu")
	raw, err := ForecastResearch(snap, rules, menu)
	if err != nil {
		t.Fatal(err)
	}
	tree, _, ok := parseResearchTree(raw)
	if !ok || len(tree.Nodes) != 4 || len(tree.Hypotheses) != 3 || *tree.Nodes[2].Parent != tree.Nodes[1].ID || tree.Hypotheses[0] != tree.Nodes[1].ID {
		t.Fatal(string(raw))
	}
	for i, q := range append(tree.Constraints, tree.Sources[0].Checks...) {
		if !slices.Equal(q.Predictions, [][]int{{1, 0, 0}, {1, 1, 0}, {1, 0, 1}}[i]) {
			t.Fatal(q)
		}
	}
	reading := fmt.Appendf(nil, `{"schema":"contractor.research.reading.v1","id":"ordinary_at","treeDigest":%q,"observed":1}`, contentdigest.Bytes(raw))
	projected, err := PrepareResearch(raw, [][]byte{reading}, nil)
	if err != nil {
		t.Fatal(err)
	}
	result, err := ResearchFrontier(raw, projected["facts"], projected["evidence"])
	var ranked frontierResult
	if err != nil || json.Unmarshal(result, &ranked) != nil || ranked.Classes != 1 || ranked.Kind != "focus" || len(ranked.Active) != 1 || ranked.Active[0] != tree.Nodes[1].ID {
		t.Fatalf("frontier %s %v", result, err)
	}
	var bundle interpretations
	if err := json.Unmarshal(rules, &bundle); err != nil {
		t.Fatal(err)
	}
	for i := range bundle.Rules {
		r := &bundle.Rules[i]
		r.Mode = "unknown"
		r.Terms = []ruleTerm{}
		r.Reason = "ambiguous"
	}
	open, err := ForecastResearch(snap, frontierJSON(t, bundle), menu)
	if err != nil || !bytes.Contains(open, []byte("contractor.research.open.v1")) {
		t.Fatal(string(open), err)
	}
	if _, err := PrepareResearch(open, nil, nil); err == nil {
		t.Fatal("open set ranked")
	}
	change := func(raw []byte, from, to string) []byte {
		if !bytes.Contains(raw, []byte(from)) {
			t.Fatal("bad fixture", from)
		}
		return bytes.Replace(raw, []byte(from), []byte(to), 1)
	}
	for _, c := range []struct {
		name    string
		s, r, m []byte
	}{
		{"stale", append(slices.Clone(snap), ' '), rules, menu},
		{"incomplete", snap, frontierJSON(t, interpretations{bundle.Schema, bundle.RegistryDigest, bundle.Rules[:3]}), menu},
		{"swapped", snap, change(rules, `"H2"`, `"H3"`), menu},
		{"code", snap, change(rules, `"ge"`, `"execute"`), menu},
		{"outside", snap, change(rules, `"amount"`, `"unlisted"`), menu},
		{"fraction", snap, change(rules, `"value": 100`, `"value": 1.5`), menu},
		{"missing_reason", snap, change(rules, "Missing threshold", " "), menu},
		{"unknown_zero", snap, change(rules, `"unknown"`, `"all"`), menu},
		{"observed", snap, rules, change(menu, `"id": "member_at"`, `"id":"member_at","observed":1`)},
		{"missing_value", snap, rules, change(menu, `"member": 0`, `"other": 0`)},
		{"duplicate", snap, rules, change(menu, "member_at", "ordinary_at")},
	} {
		t.Run(c.name, func(t *testing.T) {
			if v, err := ForecastResearch(c.s, c.r, c.m); err == nil || v != nil {
				t.Fatal("invalid forecast accepted")
			}
		})
	}
	var s ResearchRegistry
	if err := json.Unmarshal(snap, &s); err != nil {
		t.Fatal(err)
	}
	for len(s.Hypotheses) < MaxRegistryVersions {
		v := s.Hypotheses[1]
		v.Key = fmt.Sprintf("H%d", len(s.Hypotheses)+1)
		v.ID = v.Key
		s.Hypotheses = append(s.Hypotheses, v)
	}
	if _, err := s.Encode(); err != nil {
		t.Fatal(err)
	}
	s.Hypotheses = append(s.Hypotheses, RegistryVersion{Key: "H17", ID: "H17", Revision: 1, Parent: &s.Hypotheses[0].Key, Statement: "more", Scope: map[string]string{}})
	if _, err := s.Encode(); err == nil {
		t.Fatal("overflow")
	}
}

func TestResearchForecastIntegerComparisons(t *testing.T) {
	for _, c := range []struct {
		op   string
		want []int
	}{{"lt", []int{1, 0, 0}}, {"le", []int{1, 1, 0}}, {"eq", []int{0, 1, 0}}, {"ge", []int{0, 1, 1}}, {"gt", []int{0, 0, 1}}} {
		for i, want := range c.want {
			for _, mode := range []string{"any", "all"} {
				r := interpretation{Mode: mode, Terms: []ruleTerm{{"x", c.op, 0}}}
				if got := r.predict(map[string]int32{"x": int32(i - 1)}); got != want {
					t.Fatal(c.op, mode, i, got)
				}
			}
		}
	}
}

func TestResearchForecastFullMenuAndIdentity(t *testing.T) {
	s := ResearchRegistry{Schema: "contractor.research.registry.v1", AuditID: "shop", AuditRevision: 2, Fields: map[string]string{"x": "integer"}}
	a := interpretations{Schema: "contractor.research.rules.v1"}
	m := experimentMenu{Sources: []inputGroup{}, Schema: "contractor.research.menu.v1", Level: 1, Width: 4, TargetPPM: 900000}
	var parent *string
	for i := 1; i <= MaxRegistryVersions; i++ {
		key := fmt.Sprintf("H%d", i)
		s.Hypotheses = append(s.Hypotheses, RegistryVersion{Key: key, ID: key, Revision: 1, Statement: "threshold", Parent: parent, Scope: map[string]string{}})
		if i == 1 {
			parent = &key
		}
		r := interpretation{Key: key, Mode: "any"}
		for n := range 4 {
			r.Terms = append(r.Terms, ruleTerm{"x", "eq", int32(i + n)})
		}
		a.Rules = append(a.Rules, r)
	}
	for i := range MaxTreeQuestions {
		m.Constraints = append(m.Constraints, experimentInput{fmt.Sprintf("q%d", i), map[string]int32{"x": int32(i)}})
	}
	snap, err := s.Encode()
	if err != nil {
		t.Fatal(err)
	}
	a.RegistryDigest = contentdigest.Bytes(snap)
	invoke := func() []byte {
		raw, err := ForecastResearch(snap, frontierJSON(t, a), frontierJSON(t, m))
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}
	raw := invoke()
	tree, _, ok := parseResearchTree(raw)
	if !ok || len(tree.Constraints) != MaxTreeQuestions || len(tree.Hypotheses) != MaxRegistryVersions {
		t.Fatal("truncated")
	}
	for i, row := range tree.Constraints {
		for j, value := range row.Predictions {
			if (value == 1) != (i > j && i <= j+4) {
				t.Fatal(i, j, value)
			}
		}
	}
	m.Constraints[0].Values["x"] = -1
	if bytes.Equal(raw, invoke()) {
		t.Fatal("different inputs with identical answers shared a tree")
	}
	m.Constraints = append(m.Constraints, experimentInput{"extra", map[string]int32{"x": 1}})
	if _, err := ForecastResearch(snap, frontierJSON(t, a), frontierJSON(t, m)); err == nil {
		t.Fatal("accepted menu overflow")
	}
}
