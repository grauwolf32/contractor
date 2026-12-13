package contracts_test

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedRemovedWorkerRecoveryField(t *testing.T) {
	var cases []map[string]any
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "worker-recovery-template.json"), &cases); err != nil || len(cases) == 0 {
		t.Fatal(err)
	}
	template := contracts.ResolvedAgentTemplate{Toolsets: []contracts.ToolsetSelection{}}
	raw, err := json.Marshal(template)
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(raw, &template); err != nil {
		t.Fatal(err)
	}
	for _, fields := range cases {
		if err := json.Unmarshal(raw, &fields); err != nil {
			t.Fatal(err)
		}
		value, err := json.Marshal(fields)
		if err != nil {
			t.Fatal(err)
		}
		if json.Unmarshal(value, &template) == nil {
			t.Fatalf("removed recovery option accepted: %s", value)
		}
	}
}
