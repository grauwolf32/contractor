package contracts_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedWorkspaceSetTargets(t *testing.T) {
	var cases []struct {
		Name, Unit, Suffix string
		Count              int
		Valid              bool
	}
	data := contractstest.ReadFile(t, "api", "testdata", "v1alpha1", "workspace-set-target-cases.json")
	if err := json.Unmarshal(data, &cases); err != nil || len(cases) == 0 {
		t.Fatal("invalid set target cases", err)
	}
	for _, tc := range cases {
		target := strings.Repeat(tc.Unit, tc.Count) + tc.Suffix
		w := contracts.AllocationWorkspaceSpec{Mode: contracts.WorkspaceModeDirect, Sources: []contracts.AllocationWorkspaceSource{},
			Files: &[]contracts.AllocationWorkspaceFile{}, Sets: []contracts.AllocationWorkspaceFile{{Target: target}}}
		if err := w.Validate(); (err == nil) != tc.Valid {
			t.Errorf("%s: valid=%t, got %v", tc.Name, tc.Valid, err)
		}
		w.Files, w.Sets = &[]contracts.AllocationWorkspaceFile{{Target: target}}, nil
		if err := w.Validate(); err != nil {
			t.Errorf("%s: ordinary file rejected: %v", tc.Name, err)
		}
	}
}

func TestSharedLikeC4WorkspaceBindings(t *testing.T) {
	raw := contractstest.ReadFixture(t, "valid", "allocation-spec-likec4.json")
	codec := fixtureCodecs["AllocationSpec"]
	if _, err := codec.roundTrip(raw); err != nil {
		t.Fatal(err)
	}
	for _, test := range []string{"empty", "collision", "progress collision", "missing", "set output", "set namespace", "overlap", "no author", "reset", "no save", "no materials"} {
		t.Run(test, func(t *testing.T) {
			v := decodeNumbers(t, raw).(map[string]any)
			w := v["workspace"].(map[string]any)
			file := w["files"].([]any)[0].(map[string]any)
			set := w["sets"].([]any)[0].(map[string]any)
			tools := v["agentTemplate"].(map[string]any)["toolsets"].([]any)
			switch test {
			case "empty":
				file["output"] = ""
			case "collision":
				file["output"] = "architecture"
			case "progress collision":
				tools[1].(map[string]any)["tools"] = []string{"append_likec4", "finish_likec4_pass"}
				file["output"] = "progress"
			case "missing":
				delete(file, "artifact")
			case "set output":
				set["output"] = "notes"
			case "set namespace":
				set["artifact"].(map[string]any)["namespace"] = "other"
			case "overlap":
				set["target"] = "notes.md/nested"
			case "no author":
				tools[1].(map[string]any)["tools"] = []string{"read_likec4"}
			case "reset":
				tools[1].(map[string]any)["tools"] = []string{"append_likec4", "write_likec4"}
			case "no save":
				tools[0].(map[string]any)["tools"] = []string{"read_file"}
			case "no materials":
				delete(w, "sets")
				w["files"] = []any{}
				tools[0].(map[string]any)["tools"] = []string{"read_file"}
			}
			invalid, err := json.Marshal(v)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = codec.roundTrip(invalid); err == nil {
				t.Fatal("invalid workspace accepted")
			}
		})
	}
}
