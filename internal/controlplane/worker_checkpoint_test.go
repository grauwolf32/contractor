package controlplane

import (
	"encoding/json"
	"testing"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"github.com/grauwolf32/contractor/internal/runtimewire"
)

func TestSharedWorkerCheckpointArtifactRef(t *testing.T) {
	var cases []struct {
		Name   string
		Valid  bool
		Fields map[string]json.RawMessage
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "v1alpha1", "worker-checkpoint-cases.json"), &cases); err != nil || len(cases) == 0 {
		t.Fatal("missing cases", err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			fields := c.Fields
			var raw map[string]json.RawMessage
			if err := json.Unmarshal(contractstest.ReadFixture(t, "valid", "allocation-spec.json"), &raw); err != nil {
				t.Fatal(err)
			}
			for k, v := range fields {
				raw[k] = v
			}
			data, err := json.Marshal(raw)
			if err != nil {
				t.Fatal(err)
			}
			value, err := contracts.DecodePrivateStrict[control.AllocationSpec](data)
			if (err == nil) != c.Valid {
				t.Fatalf("expected valid=%v, got %v", c.Valid, err)
			}
			if err != nil {
				return
			}
			var wire pb.AllocationSpec
			if err := runtimewire.Encode(value, &wire); err != nil {
				t.Fatal(err)
			}
			var decoded control.AllocationSpec
			if err := runtimewire.Decode(&wire, &decoded); err != nil || decoded.Validate() != nil {
				t.Fatalf("allocation wire: %v / %v", err, decoded.Validate())
			}
			if (decoded.Checkpoint == nil) != (value.Checkpoint == nil) || value.Checkpoint != nil && !value.Checkpoint.Artifact.SameExact(decoded.Checkpoint.Artifact) {
				t.Fatal("checkpoint changed")
			}
		})
	}
}

func TestWorkerCheckpointArtifactRefReplay(t *testing.T) {
	b := testBinding(t, "builder", "builder", testTemplate(t))
	b.AskHuman = &contracts.HumanQuestionPolicy{SourceStageExecutionID: "producer", Options: []string{"text", "both"}}
	ref := contracts.CheckpointBinding("run", "producer")
	revision := "opaque-1"
	ref.Revision = &revision
	b.Checkpoint = &contracts.WorkerCheckpoint{Mode: "resume", Artifact: ref}
	req := ReservationRequest{RunID: "run", StageExecutionID: "consumer", Bindings: []BindingRequirement{b}}
	old, bindings, err := normalizeReservationRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	grant := cloneAllocationGrant(AllocationGrant{AskHuman: b.AskHuman, Checkpoint: b.Checkpoint})
	revision = "opaque-2"
	changed, _, err := normalizeReservationRequest(req)
	if err != nil || changed == old || *grant.Checkpoint.Artifact.Revision != "opaque-1" || *bindings[0].Checkpoint.Artifact.Revision != "opaque-1" {
		t.Fatal("lost exact preparation identity", err)
	}
	b.AskHuman.Options[0] = "json"
	again, _, err := normalizeReservationRequest(req)
	if err != nil || again == changed || grant.AskHuman.Options[0] != "text" {
		t.Fatal("lost question policy", err)
	}
	req.StageExecutionID = "producer"
	if _, _, err := normalizeReservationRequest(req); err == nil {
		t.Fatal("producer received a resume pin")
	}
}
