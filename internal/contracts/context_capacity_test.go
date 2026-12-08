package contracts_test

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedAuxiliaryContextCapacity(t *testing.T) {
	data := contractstest.ReadFile(t, "api", "testdata", "auxiliary-context-capacity.json")
	var fixture struct {
		Cases []struct {
			Name       string `json:"name"`
			InputBytes int64  `json:"inputBytes"`
			Messages   int    `json:"messages"`
			Window     int    `json:"window"`
			Output     int    `json:"output"`
			Total      int    `json:"total"`
			Fits       bool   `json:"fits"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	if len(fixture.Cases) == 0 {
		t.Fatal("empty fixture")
	}
	for _, c := range fixture.Cases {
		t.Run(c.Name, func(t *testing.T) {
			if got := contracts.AuxiliaryRequestFits(c.InputBytes, c.Messages, c.Window, c.Output, c.Total); got != c.Fits {
				t.Fatalf("fits=%v, want %v", got, c.Fits)
			}
		})
	}
}
