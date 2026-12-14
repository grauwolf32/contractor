package artifactops

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedResearchObservation(t *testing.T) {
	var cases []struct {
		Name                                       string
		Proposals, Decision, Measurement, Expected json.RawMessage
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "research-observation.json"), &cases); err != nil || len(cases) < 15 {
		t.Fatal("missing shared vectors", err)
	}
	for _, tc := range cases {
		t.Run(tc.Name, func(t *testing.T) {
			got, err := ObserveResearch(tc.Proposals, tc.Decision, tc.Measurement)
			if string(tc.Expected) == "null" {
				if err == nil || got != nil {
					t.Fatalf("accepted invalid observation: %s", got)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			var actual, expected proposalSet
			if err = json.Unmarshal(got, &actual); err != nil {
				t.Fatal(err)
			}
			if err = json.Unmarshal(tc.Expected, &expected); err != nil || !reflect.DeepEqual(actual, expected) {
				t.Fatalf("next state: %s (%v)", got, err)
			}
			replay, err := ObserveResearch(tc.Proposals, tc.Decision, tc.Measurement)
			if err != nil || !bytes.Equal(got, replay) {
				t.Fatal("changed deterministic replay", err)
			}
			for i := range 3 {
				inputs := [][]byte{tc.Proposals, tc.Decision, tc.Measurement}
				inputs[i] = append(bytes.Clone(inputs[i]), bytes.Repeat([]byte(" "), MaxResearchBytes-len(inputs[i]))...)
				if _, err = ObserveResearch(inputs[0], inputs[1], inputs[2]); err != nil {
					t.Fatal("maximum padded input", err)
				}
				inputs[i] = append(inputs[i], ' ')
				if _, err = ObserveResearch(inputs[0], inputs[1], inputs[2]); err == nil {
					t.Fatal("oversized input")
				}
			}
			if _, err = ObserveResearch(got, tc.Decision, tc.Measurement); err == nil {
				t.Fatal("measured an already observed ID")
			}
		})
	}
}

func TestResearchObservationCapacity(t *testing.T) {
	p := proposalSet{Schema: "contractor.research.proposals.v1", Hypotheses: []string{"A", "B"}, Observations: []observation{}, Checks: []forecast{{ID: "q", Predictions: []int{0, 1}}}}
	for i := range 8 {
		p.Observations = append(p.Observations, observation{ID: string(rune('a' + i)), Predictions: []int{0, 1}, Observed: 0})
	}
	raw, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	d, err := SelectResearch(raw, "adaptive")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = ObserveResearch(raw, d, []byte(`{"schema":"contractor.research.measurement.v1","id":"q","observed":0}`)); err == nil {
		t.Fatal("exceeded eight observations")
	}
}
