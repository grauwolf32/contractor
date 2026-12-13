package auditstrategy

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func material(i int) contracts.MaterialDescriptor {
	return contracts.MaterialDescriptor{
		ScopeKind: "audit", ScopeID: "review", Digest: contentdigest.Bytes([]byte("table")),
		Ref:       contracts.ArtifactRef{Namespace: "sheet", Name: fmt.Sprintf("sheet-%d", i), Revision: new("rev")},
		MediaType: "application/json", SizeBytes: 5,
	}
}

func selection() *Selection {
	return &Selection{
		Header:       Header{HasNew: true, RemainingTasks: 1, RemainingRuns: 1},
		New:          []Observation{{TaskID: "new", Ordinal: 3, Result: new(material(3))}},
		Previous:     []Observation{{TaskID: "prior", Ordinal: 1, GapCode: new("missing")}},
		WantsResults: true,
		Occupied:     Occupied{Materials: []contracts.MaterialDescriptor{}, Documents: []contracts.MaterialDescriptor{}},
	}
}

func TestRejectMalformedSnapshots(t *testing.T) {
	for name, change := range map[string]func(*Selection){
		"header mismatch":         func(s *Selection) { s.Header.HasNew = false },
		"negative":                func(s *Selection) { s.Header.RemainingRuns = -1 },
		"missing reason":          func(s *Selection) { s.Previous[0].GapCode = nil },
		"blank reason":            func(s *Selection) { s.Previous[0].GapCode = new(" ") },
		"ordinal":                 func(s *Selection) { s.Previous[0].Ordinal = 3 },
		"reversed":                func(s *Selection) { s.Previous[0].Ordinal = 4 },
		"duplicate ID":            func(s *Selection) { s.New[0].TaskID = "prior" },
		"not exact":               func(s *Selection) { s.New[0].Result.Ref.Revision = nil },
		"invalid ignored history": func(s *Selection) { s.WantsResults = false; s.Previous[0].TaskID = "" },
		"oversized":               func(s *Selection) { s.New = make([]Observation, contracts.MaxSelectedMaterials+1) },
		"document size": func(s *Selection) {
			m := material(0)
			m.SizeBytes = contracts.MaxMaterialDescriptorBytes + 1
			s.Occupied.Documents = append(s.Occupied.Documents, m)
		},
	} {
		t.Run(name, func(t *testing.T) {
			s := selection()
			change(s)
			got, err := Decide(NewRequest(Snapshot{Select: s}))
			if err == nil || !reflect.DeepEqual(got, Decision{}) {
				t.Fatalf("partial or valid answer: %#v %v", got, err)
			}
		})
	}
}

func TestFullCapacityAndPrefix(t *testing.T) {
	s := selection()
	for i := 0; i < contracts.MaxSelectedMaterials; i++ {
		s.Occupied.Materials = append(s.Occupied.Materials, material(i))
	}
	// The first row is already occupied. A different exact source with
	// identical bytes does not fit. Do not jump over it for a later gap.
	s.New = append(s.New, Observation{TaskID: "other", Ordinal: 4, Result: new(material(99))},
		Observation{TaskID: "gap", Ordinal: 5, GapCode: new("missing")})
	request := NewRequest(Snapshot{Select: s})
	want := Decision{Kind: "continue", IDs: []string{"prior", "new"}, Results: []contracts.MaterialDescriptor{material(3)}, Through: 3}
	if got, err := Decide(request); err != nil || !reflect.DeepEqual(got, want) {
		t.Fatal(got, err)
	}
	s.New = s.New[1:]
	if got, err := Decide(request); err != nil || got.Reason != "material-budget-exhausted" || got.Through != 0 {
		t.Fatal(got, err)
	}
}

func TestDocumentAccounting(t *testing.T) {
	s := selection()
	s.New[0].Result = nil
	s.New[0].GapCode = new("missing")
	m := material(0)
	m.SizeBytes = contracts.MaxMaterialDescriptorBytes - 128
	s.Occupied.Documents = []contracts.MaterialDescriptor{m, m}
	request := NewRequest(Snapshot{Select: s})
	check := func(want Decision) {
		t.Helper()
		before, _ := contentdigest.CanonicalJSON(request)
		got, err := Decide(request)
		after, _ := contentdigest.CanonicalJSON(request)
		if err != nil || before != after || !reflect.DeepEqual(got, want) {
			t.Fatal(got, err)
		}
	}
	check(Decision{Kind: "continue", IDs: []string{"prior", "new"}, Results: []contracts.MaterialDescriptor{}, Through: 3})
	s.Occupied.Documents[1].Ref.Name = "distinct"
	s.Occupied.Documents[1].SizeBytes = 128
	check(Decision{Kind: "stop", Reason: "material-budget-exhausted"})
	s.WantsResults = false
	check(Decision{Kind: "continue", IDs: []string{"new"}, Results: []contracts.MaterialDescriptor{}, Through: 3})
	s.Header.RemainingTasks = 0
	check(Decision{Kind: "stop", Reason: "task-budget-exhausted"})
	s.Header.HasNew = false
	s.New = []Observation{}
	check(Decision{Kind: "stop", Reason: NoNewWork})
}
