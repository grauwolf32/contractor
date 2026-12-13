package contracts_test

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedLikeC4WorkspaceBindings(t *testing.T) {
	raw := contractstest.ReadFixture(t, "valid", "allocation-spec-likec4.json")
	codec := fixtureCodecs["AllocationSpec"]
	if _, err := codec.roundTrip(raw); err != nil {
		t.Fatal(err)
	}
	for _, test := range []string{"empty", "collision", "missing", "set output", "set namespace", "overlap", "no author", "reset", "no save", "no materials"} {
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
