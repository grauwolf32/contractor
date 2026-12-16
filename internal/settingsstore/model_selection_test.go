package settingsstore

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

type modelProfileIDCases struct {
	SelectionRoles []string `json:"selectionRoles"`
	Valid          []string `json:"valid"`
	Invalid        []string `json:"invalid"`
}

func sharedModelProfileIDCases(t *testing.T) modelProfileIDCases {
	t.Helper()
	var cases modelProfileIDCases
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "model-profile-id-cases.json"), &cases); err != nil {
		t.Fatal(err)
	}
	return cases
}

func TestSharedModelProfileIDs(t *testing.T) {
	cases := sharedModelProfileIDCases(t)
	roles := make(map[string]string)
	for _, role := range cases.SelectionRoles {
		roles[role] = "fixture"
	}
	if err := (ModelSelectionValue{DefaultModel: "fixture", Roles: roles}).Validate(); err != nil {
		t.Fatal(err)
	}
	for _, group := range []struct {
		values []string
		valid  bool
	}{{cases.Valid, true}, {cases.Invalid, false}} {
		for _, value := range group.values {
			for _, selection := range []ModelSelectionValue{
				{DefaultModel: value, Roles: map[string]string{}},
				{DefaultModel: "fixture", Roles: map[string]string{"summarizer": value}},
				{DefaultModel: "fixture", Roles: map[string]string{"assistant": value}},
			} {
				if got := selection.Validate() == nil; got != group.valid {
					t.Fatalf("model ID %q valid=%v, want %v", value, got, group.valid)
				}
			}
		}
	}
}
