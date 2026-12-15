package runtimewire

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
)

func decodeTimestampCase[T contracts.Validatable](raw []byte) error {
	_, err := contracts.DecodePrivateStrict[T](raw)
	return err
}

func TestSharedPrivateTimestamps(t *testing.T) {
	var cases struct{ Valid, Invalid []string }
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "v1alpha1", "private-timestamps.json"), &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases.Valid) == 0 || len(cases.Invalid) == 0 {
		t.Fatal("missing timestamp cases")
	}
	for _, tc := range []struct {
		file   string
		fields []string
		decode func([]byte) error
	}{
		{"agent-registration.json", []string{"startedAt"}, decodeTimestampCase[control.AgentRegistration]},
		{"finalize-allocation.json", []string{"deadline"}, decodeTimestampCase[control.FinalizeAllocationRequest]},
		{"abort-allocation.json", []string{"deadline"}, decodeTimestampCase[control.AbortAllocationRequest]},
		{"allocation-spec.json", []string{"leaseExpiresAt"}, decodeTimestampCase[control.AllocationSpec]},
		{"stage-content-request.json", []string{"deadline"}, decodeTimestampCase[contracts.StageContentRequest]},
		{"allocation-final-response.json", []string{"report.startedAt", "report.finishedAt"}, decodeTimestampCase[reporting.AllocationFinalResponse]},
		{"allocation-spec-engagement-metadata.json", []string{"engagement.authorizedAt"}, decodeTimestampCase[control.AllocationSpec]},
	} {
		t.Run(tc.file, func(t *testing.T) {
			var doc map[string]any
			if err := json.Unmarshal(contractstest.ReadFixture(t, "valid", tc.file), &doc); err != nil {
				t.Fatal(err)
			}
			for i, stamp := range append(cases.Valid, cases.Invalid...) {
				for _, path := range tc.fields {
					obj := doc
					keys := strings.Split(path, ".")
					for _, key := range keys[:len(keys)-1] {
						obj = obj[key].(map[string]any)
					}
					key := keys[len(keys)-1]
					if _, ok := obj[key]; !ok {
						t.Fatalf("no field %s", path)
					}
					obj[key] = stamp
				}
				raw, err := json.Marshal(doc)
				if err != nil {
					t.Fatal(err)
				}
				if err := tc.decode(raw); (err == nil) != (i < len(cases.Valid)) {
					t.Errorf("timestamp %q: %v", stamp, err)
				}
			}
		})
	}
}
