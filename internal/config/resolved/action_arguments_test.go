package resolved

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

func TestActionParameterDescriptionRequiredOnlyOnWire(t *testing.T) {
	const ordinary = `{"required":true,"maxLength":5}`
	var slot ParameterSlot
	if err := strictjson.Decode([]byte(ordinary), &slot); err != nil || slot.Validate() != nil {
		t.Fatalf("ordinary parameter rejected: %v, %v", err, slot.Validate())
	}
	if data, err := json.Marshal(slot); err != nil || string(data) != ordinary {
		t.Fatalf("ordinary parameter encoding changed: %s, %v", data, err)
	}
	var field contracts.ActionParameter
	if err := strictjson.Decode([]byte(ordinary), &field); err == nil {
		t.Fatal("action accepted omitted description")
	}
	if err := strictjson.Decode([]byte(`{"required":true,"maxLength":5,"description":" "}`), &field); err != nil || field.Validate(true) == nil {
		t.Fatalf("expected a blank description to fail validation after decoding, got %v", err)
	}
}
