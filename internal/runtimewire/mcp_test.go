package runtimewire

import (
	"encoding/json"
	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"google.golang.org/protobuf/proto"
	"testing"
)

func TestSharedMCPProtobufCapabilityRoundTrip(t *testing.T) {
	var cases struct {
		Capabilities []struct {
			Name  string
			Value json.RawMessage
			Valid bool
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "selection-and-capability-cases.json"), &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases.Capabilities {
		if !c.Valid {
			continue
		}
		t.Run(c.Name, func(t *testing.T) {
			message := new(pb.ToolsetCapability)
			if err := encodeMessage(c.Value, message.ProtoReflect()); err != nil {
				t.Fatal(err)
			}
			raw, err := proto.Marshal(message)
			if err != nil {
				t.Fatal(err)
			}
			parsed := new(pb.ToolsetCapability)
			if err := proto.Unmarshal(raw, parsed); err != nil {
				t.Fatal(err)
			}
			decoded, err := decodeMessage(parsed.ProtoReflect())
			if err != nil {
				t.Fatal(err)
			}
			contractstest.AssertSemanticJSONEqual(t, c.Value, decoded)
		})
	}
}
