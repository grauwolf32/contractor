package contracts_test

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

func TestSharedPinnedQualificationVersions(t *testing.T) {
	var fixture struct {
		Ordinary, Qualified string
		Limitations         []string
		ExtraBytes          int `json:"extra_bytes"`
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "audit-common", "overview-qualification.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	for version, supported := range map[string]bool{fixture.Ordinary: true, fixture.Qualified: true, "other": false} {
		agent := contracts.ResolvedAgentTemplate{Toolsets: []contracts.ToolsetSelection{{
			Ref:   contracts.ToolsetRef{ToolsetID: "audit-proposals", Version: version},
			Tools: []string{"read_hypothesis_results", "submit_hypothesis_proposals"},
		}}}
		if agent.SelectsHypothesisProposals() != supported {
			t.Fatal("proposal binding", version)
		}
	}
	size := func(values, markers []string) int {
		data, err := strictjson.Canonical(map[string]any{"limitations": values, "truncated_fields": markers})
		if err != nil {
			t.Fatal(err)
		}
		return len(data)
	}
	delta := size(fixture.Limitations, []string{}) - size(fixture.Limitations[:1], []string{"limitations"})
	if delta != fixture.ExtraBytes || delta != 512 {
		t.Fatal("escaped qualification cost", delta)
	}
}
