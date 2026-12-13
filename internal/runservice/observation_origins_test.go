package runservice

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedVerifiedObservationInputs(t *testing.T) {
	var cases []struct {
		Input  auditstore.ObservationInput
		Handle string
		Origin auditcontract.ObservationOrigin
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "audit-common", "observation-origins.json"), &cases); err != nil || len(cases) != 5 {
		t.Fatal(err)
	}
	var intent auditstore.RunCreationIntent
	intent.ProjectID = "books"
	intent.Execution.AuditID = "audit-1"
	var labels observationLabels
	for _, tc := range cases {
		var item auditcontract.ProposalObservation
		if err := labels.add(&item, tc.Input, intent); err != nil || item.DirectInputs[tc.Handle] != tc.Origin || len(item.DirectInputs) != 2 {
			t.Fatal(item, err)
		}
	}
	intent.ProjectID = "other"
	if err := labels.add(&auditcontract.ProposalObservation{}, cases[0].Input, intent); err == nil {
		t.Fatal("cross-project binding")
	}
}
