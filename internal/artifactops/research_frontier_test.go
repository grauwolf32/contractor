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

func frontierFixture(t *testing.T, name string) []byte {
	t.Helper()
	return contractstest.ReadFile(t, "internal", "artifactops", "testdata", "frontier", name+".json")
}

func frontierJSON(t *testing.T, v any) []byte {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func rankFrontier(t *testing.T, p researchTree, hard, soft []treeReading) frontierResult {
	t.Helper()
	tree := frontierJSON(t, p)
	digest := contentdigest.Bytes(tree)
	facts := frontierJSON(t, treeReadings{"contractor.research.facts.v1", digest, hard})
	evidence := frontierJSON(t, treeReadings{"contractor.research.evidence.v1", digest, soft})
	data, err := ResearchFrontier(tree, facts, evidence)
	if err != nil {
		t.Fatal(err)
	}
	var result frontierResult
	if !decodeResearch(data, &result) || result.Schema != "contractor.research.frontier.v1" || result.TreeDigest != digest {
		t.Fatal("wrong output shape or binding")
	}
	return result
}

func TestResearchFrontierRevisitsFullTree(t *testing.T) {
	tree, facts := frontierFixture(t, "tree"), frontierFixture(t, "facts")
	for _, test := range []struct {
		name    string
		active  []string
		support int
	}{
		{"evidence", []string{"member", "amount"}, 853018},
		{"updated", []string{"amount"}, 971662},
	} {
		body, err := ResearchFrontier(tree, facts, frontierFixture(t, test.name))
		if err != nil {
			t.Fatal(err)
		}
		var r frontierResult
		if !decodeResearch(body, &r) || r.Kind != "focus" || r.Classes != 3 || !slices.Equal(r.Active, test.active) || !slices.Equal(r.Excluded, []string{"member"}) || len(r.Rank) != 2 || r.Rank[0].SupportPPM != test.support {
			t.Fatalf("%s: %s", test.name, body)
		}
		// The concrete parent fails the constraint, but its child survives.
		for _, b := range r.Rank {
			if b.ID == "member" && !slices.Equal(b.Hypotheses, []string{"both"}) {
				t.Fatal("child lost")
			}
		}
	}
	var p researchTree
	if !decodeResearch(tree, &p) {
		t.Fatal("fixture")
	}
	p.Width = 1
	h := []treeReading{{"member_low", 0}}
	e := []treeReading{{"ordinary_at", 0}, {"ordinary_over", 0}}
	a := rankFrontier(t, p, h, e)
	b := rankFrontier(t, p, h, append(e, treeReading{"fresh_over", 1}))
	if !slices.Equal(a.Active, []string{"member"}) || !slices.Equal(b.Active, []string{"amount"}) {
		t.Fatal("excluded branch could not return")
	}
}

func TestResearchFrontierSharedSource(t *testing.T) {
	var p researchTree
	if !decodeResearch(frontierFixture(t, "tree"), &p) {
		t.Fatal("fixture")
	}
	h := []treeReading{{"member_low", 0}}
	e := []treeReading{{"ordinary_at", 0}, {"ordinary_over", 0}}
	a := rankFrontier(t, p, h, e)
	again := rankFrontier(t, p, append(h, h[0]), []treeReading{e[1], e[0], e[0]})
	if !bytes.Equal(frontierJSON(t, a), frontierJSON(t, again)) {
		t.Fatal("duplicate observation or order changed result")
	}
	// Joint likelihood of two matches is .9*.95² + .1*.05².
	// The three surviving weights are .8125, .0925, .0475.
	if a.Rank[0].SupportPPM != 812500*1000000/952500 {
		t.Fatal("wrong joint mass")
	}
	p.Sources[0].Flip = 0
	independent := rankFrontier(t, p, h, e)
	if independent.Rank[0].SupportPPM != 902500*1000000/952500 {
		t.Fatal("wrong independent mass")
	}
	p.Level = 2
	deeper := rankFrontier(t, p, h, e)
	if len(deeper.Rank) != 3 || deeper.Rank[0].ID != "both" {
		t.Fatal("level ignored")
	}
}

func TestResearchFrontierDistinctCoverage(t *testing.T) {
	root := "root"
	p := researchTree{Schema: "contractor.research.tree.v1", Width: 4, TargetPPM: 950000, Level: 1,
		Nodes:      []treeNode{{"a", &root}, {"b", &root}, {"c", &root}, {root, nil}},
		Hypotheses: []string{"a", "b", "c"}, Constraints: []forecast{{"x", []int{1, 1, 0}}, {"y", []int{1, 1, 1}}}, Sources: []forecastSource{}}
	empty := []treeReading{}
	r := rankFrontier(t, p, empty, empty)
	if r.Classes != 2 || r.CoveredPPM != 1000000 || !slices.Equal(r.Active, []string{"a", "c"}) || len(r.Rank) != 3 || r.Rank[0].SupportPPM != 500000 {
		t.Fatal("duplicate forecast counted as another class", r)
	}
	nofit := rankFrontier(t, p, []treeReading{{"y", 0}}, empty)
	if nofit.Kind != "expand" || len(nofit.Active) != 0 || len(nofit.Rank) != 0 || nofit.Classes != 0 || len(nofit.Excluded) != 3 {
		t.Fatal("empty support must not yield a conclusion")
	}
	single := rankFrontier(t, p, []treeReading{{"x", 0}}, empty)
	if single.Kind != "focus" || !slices.Equal(single.Active, []string{"c"}) {
		t.Fatal("a unique rule is still only a search priority")
	}
}

func completeResearchTree() researchTree {
	p := researchTree{Schema: "contractor.research.tree.v1", Width: 4, TargetPPM: 950000, Level: 6, Constraints: []forecast{}, Sources: []forecastSource{}}
	for i := 1; i <= 127; i++ {
		n := treeNode{ID: fmt.Sprintf("n%03d", i)}
		if i > 1 {
			parent := fmt.Sprintf("n%03d", i/2)
			n.Parent = &parent
		}
		p.Nodes = append(p.Nodes, n)
		if i >= 64 {
			p.Hypotheses = append(p.Hypotheses, n.ID)
		}
	}
	return p
}

func TestResearchFrontierMaximum(t *testing.T) {
	p := completeResearchTree()
	e := []treeReading{}
	for i := range 24 {
		q := forecast{ID: fmt.Sprintf("q%d", i)}
		for j := range 64 {
			q.Predictions = append(q.Predictions, (j>>(i%6))&1)
		}
		p.Sources = append(p.Sources, forecastSource{q.ID, 1, 0, []forecast{q}})
		e = append(e, treeReading{q.ID, 1})
	}
	r := rankFrontier(t, p, []treeReading{}, []treeReading{})
	if r.Classes != 64 || len(r.Active) != 4 || r.CoveredPPM != 62500 || len(r.Rank) != 64 {
		t.Fatal("maximum tree")
	}
	r = rankFrontier(t, p, []treeReading{}, e)
	if r.Classes != 64 || !slices.Equal(r.Active, []string{"n127"}) || r.CoveredPPM != 999999 {
		t.Fatal("lost narrow likelihood or high bit")
	}
}

func TestResearchFrontierRejectsInvalid(t *testing.T) {
	tree, facts, ev := frontierFixture(t, "tree"), frontierFixture(t, "facts"), frontierFixture(t, "evidence")
	for _, bad := range [][]byte{append(bytes.Clone(tree), ' '), append(bytes.Clone(tree), bytes.Repeat([]byte(" "), MaxResearchBytes)...), {0xff}} {
		if _, err := ResearchFrontier(bad, facts, ev); err == nil {
			t.Fatal("accepted stale or oversize tree")
		}
	}
	for _, pair := range [][2]string{{"ordinary_at", "member_low"}, {"ordinary_at", "absent"}, {"\"observed\": 0", "\"observed\": null"}, {"\"observed\": 0", "\"observed\": 0, \"observed\": 1"}, {"\"observed\": 0", "\"observed\": 2"}, {"\"observed\": 0", "\"Observed\": 0"}, {"\"observed\": 0", "\"observed\": 0, \"truth\": 1"}, {"\"rows\": [", "\"rows\": [{\"id\":\"ordinary_at\",\"observed\":1},"}} {
		bad := bytes.Replace(ev, []byte(pair[0]), []byte(pair[1]), 1)
		if _, err := ResearchFrontier(tree, facts, bad); err == nil || bytes.Equal(bad, ev) {
			t.Fatal(pair)
		}
	}
	for _, pair := range [][2]string{
		{`"id": "bonus"`, `"id": "bonus", "parent": null`},
		{`"parent": "bonus"`, `"parent": "above"`},
		{`"parent": "bonus"`, `"parent": "absent"`},
		{`, "parent": "bonus"`, ""},
		{`"width": 4`, `"width": 5`}, {`"targetPpm": 950000`, `"targetPpm": 0`}, {`"level": 1`, `"level": 7`},
		{`"amount", "above"`, `"amount", "amount"`},
		{`"member_low"`, `"ordinary_over"`},
		{`[0, 0, 1, 0]`, `[0, 0, 1, 2]`},
		{`[0, 0, 1, 0]`, `[0, 0, 1]`},
		{`"independent"`, `"ledger"`},
		{`"noisePermille": 50`, `"noisePermille": 0`},
		{`"sharedFlipPermille": 100`, `"sharedFlipPermille": 500`},
	} {
		bad := bytes.Replace(tree, []byte(pair[0]), []byte(pair[1]), 1)
		swap := func(b []byte) []byte {
			return bytes.ReplaceAll(b, []byte(contentdigest.Bytes(tree)), []byte(contentdigest.Bytes(bad)))
		}
		if _, err := ResearchFrontier(bad, swap(facts), swap(ev)); err == nil || bytes.Equal(bad, tree) {
			t.Fatal(pair)
		}
	}
}

// Compare every ten-bit observation in the six-variable experiment with
// a direct sum over complete laws and the two states of the common cause.
func TestResearchFrontierJointEnumeration(t *testing.T) {
	p := completeResearchTree()
	p.Level = 4
	p.TargetPPM = 1000000
	var words [64]int
	fact := forecast{ID: "relation"}
	for i := range words {
		a, b, c, d, e, f := i>>5, i>>4&1, i>>3&1, i>>2&1, i>>1&1, i&1
		words[i] = i<<4 | (a ^ b ^ d) | (a^c^e)<<1 | (b^c^f)<<2 | (d^e^f)<<3
		fact.Predictions = append(fact.Predictions, a^f)
	}
	p.Constraints = []forecast{fact}
	const shift = 1<<9 | 3 // a and the two parity questions that depend on a
	p.Sources = []forecastSource{{ID: "common", Noise: 60, Flip: 100}, {ID: "other", Noise: 60}}
	rows := make([]treeReading, 10)
	for j := range rows {
		q := forecast{ID: fmt.Sprintf("signal%d", j)}
		for _, w := range words {
			q.Predictions = append(q.Predictions, w>>j&1)
		}
		group := 1
		if (1<<j)&shift != 0 {
			group = 0
		}
		p.Sources[group].Checks = append(p.Sources[group].Checks, q)
		rows[j].ID = q.ID
	}
	// Cancel the common denominator 10*50^10. All 1024 weights sum to
	// 976562500000000000 and fit in int64, including after grouping.
	var likelihood [1024]int64
	for delta := range likelihood {
		for _, cause := range []int{0, shift} {
			count := int64(1)
			if cause == 0 {
				count = 9
			}
			for bit := range 10 {
				if (delta^cause)>>bit&1 == 0 {
					count *= 47
				} else {
					count *= 3
				}
			}
			likelihood[delta] += count
		}
	}
	for signal := range 1024 {
		for j := range rows {
			rows[j].Observed = signal >> j & 1
		}
		result := rankFrontier(t, p, []treeReading{{"relation", 1}}, rows)
		var weights [16]int64
		for i, word := range words {
			if fact.Predictions[i] == 1 {
				weights[i>>2] += likelihood[signal^word]
			}
		}
		if len(result.Active) != 4 || result.Classes != 32 {
			t.Fatal("lost distinct alternatives", signal)
		}
		for j, id := range result.Active {
			best := slices.Index(weights[:], slices.Max(weights[:]))
			if id != fmt.Sprintf("n%03d", 16+best) {
				t.Fatalf("signal %d rank %d: %s vs %d", signal, j, id, 16+best)
			}
			weights[best] = 0
		}
	}
}
