package artifactops

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedResearchSelection(t *testing.T) {
	var cases []struct {
		Name     string
		Input    json.RawMessage
		Rank     [][]any
		Expected map[string][2]string
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "research-selection.json"), &cases); err != nil || len(cases) < 8 {
		t.Fatalf("fixtures: %v", err)
	}
	for _, tc := range cases {
		t.Run(tc.Name, func(t *testing.T) {
			if len(tc.Expected) != 4 {
				t.Fatal("missing policy")
			}
			for strategy, expected := range tc.Expected {
				out, err := SelectResearch(tc.Input, strategy)
				if err != nil {
					t.Fatal(err)
				}
				var got probeDecision
				if err := json.Unmarshal(out, &got); err != nil {
					t.Fatal(err)
				}
				kind, choice, _ := strings.Cut(expected[0], " ")
				if got.Schema != "contractor.research.decision.v1" || got.Strategy != strategy || got.Kind != kind || got.Choice != choice || got.Reason != expected[1] || len(got.Rank) != len(tc.Rank) {
					t.Fatalf("%s wanted %v, got %s", strategy, expected, out)
				}
				if choice == "" && bytes.Contains(out, []byte(`"choice"`)) {
					t.Fatal("stop has choice")
				}
				for i, row := range tc.Rank {
					if got.Rank[i].ID != row[0] || float64(got.Rank[i].Disagreements) != row[1] {
						t.Fatalf("rank %s expected %v", out, tc.Rank)
					}
				}
			}
		})
	}
}

func TestResearchProposalValidation(t *testing.T) {
	const good = `{"schema":"contractor.research.proposals.v1","hypotheses":["A","B"],"observations":[{"id":"f","predictions":[1,2],"observed":1}],"checks":[{"id":"q","predictions":[0,1]}]}`
	for _, policy := range []string{"", "naive", "Adaptive", "unknown"} {
		if _, err := SelectResearch([]byte(good), policy); err == nil {
			t.Fatal("invalid strategy", policy)
		}
	}
	if _, err := SelectResearch([]byte(good), "adaptive"); err != nil {
		t.Fatal(err)
	}
	for _, bad := range [][2]string{
		{`.v1`, `.v2`}, {`"schema"`, `"Schema"`}, {`"checks"`, `"checks":[],"checks"`},
		{`"observed":1`, `"observed":null`}, {`,"observed":1`, ``},
		{`"q"`, `"f"`}, {`"q"`, `"bad/path"`}, {`"q"`, `"q","observed":0`},
		{`"q"`, `"q","strategy":"adaptive"`}, {`"q"`, `"q","ID":"alias"`},
		{`[0,1]`, `[0,null]`}, {`[0,1]`, `[0]`}, {`[0,1]`, `[0,1000001]`},
		{`[0,1]`, `[0,1.0]`}, {`[0,1]`, `[0,true]`}, {`[1,2]`, `[-1,0]`},
		{`"observed":1`, `"observed":-1`},
		{`"A","B"`, `"A","A"`}, {`"A","B"`, `"A"`}, {`"A"`, `"é"`},
		{`"id":"f"`, `"id":"f","predictions":[1,2],"observed":2},{"id":"f"`},
		{`"id":"f"`, `"id":"f","predictions":[2,1],"observed":1},{"id":"f"`},
		{`"id":"q"`, `"id":"q","predictions":[1,2]},{"id":"q"`},
		{`"q"`, `"` + strings.Repeat("x", 49) + `"`}, {`"q"`, "\"\xff\""},
		{`"checks":[`, `"checks":null,"x":[`}, {`}]}`, `}]}{}`},
	} {
		raw := strings.Replace(good, bad[0], bad[1], 1)
		if raw == good {
			t.Fatal("fixture drift", bad)
		}
		if data, err := SelectResearch([]byte(raw), "adaptive"); err == nil || data != nil {
			t.Errorf("accepted %q", raw)
		}
	}
}

func TestResearchProposalBoundaries(t *testing.T) {
	p := proposalSet{Schema: "contractor.research.proposals.v1", Hypotheses: []string{"D", "A", "B", strings.Repeat("x", 48)}}
	for i := range 8 {
		p.Observations = append(p.Observations, observation{fmt.Sprintf("f%d", i), []int{1, 0, 2, 1_000_000}, 1_000_000})
	}
	for i := range 16 {
		p.Checks = append(p.Checks, forecast{fmt.Sprintf("q%d", i), []int{0, 1, 2, 3}})
	}
	check := func(want bool) {
		t.Helper()
		raw, err := json.Marshal(p)
		if err != nil {
			t.Fatal(err)
		}
		raw = append(raw, bytes.Repeat([]byte(" "), MaxResearchBytes-len(raw))...)
		out, err := SelectResearch(raw, "adaptive")
		if (err == nil) != want || want && !bytes.Contains(out, []byte(`"choice":"q0"`)) {
			t.Fatalf("wanted valid %t, got %s %v", want, out, err)
		}
		if _, err := SelectResearch(append(raw, ' '), "adaptive"); err == nil {
			t.Fatal("accepted oversized proposal")
		}
	}
	check(true)
	p.Observations = append(p.Observations, p.Observations[0])
	check(false)
	p.Observations = p.Observations[:8]
	p.Checks = append(p.Checks, forecast{"another", []int{0, 1, 2, 3}})
	check(false)
}
