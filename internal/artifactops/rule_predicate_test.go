package artifactops

import (
	"encoding/json"
	"testing"
)

func TestSharedRulePredicates(t *testing.T) {
	for _, op := range []string{"lt", "le", "eq", "ge", "gt"} {
		for _, n := range []int32{-1, 0, 1} {
			binary := interpretation{Mode: "all", Terms: []ruleTerm{{"x", op, 0}}}
			conditions := []condition{{"x", op, json.RawMessage("0")}}
			if !binary.valid(map[string]string{"x": "x"}) || !(vocabulary{Types: map[string]string{"x": "integer"}}).conditions(conditions) {
				t.Fatalf("invalid %s", op)
			}
			if (binary.predict(map[string]int32{"x": n}) == 1) != matchesAll(conditions, map[string]any{"x": n}) {
				t.Fatalf("disagreement at %d %s 0", n, op)
			}
		}
	}
	for _, tc := range []struct {
		input   any
		op      string
		operand any
		want    bool
	}{
		{false, "eq", false, true}, {"a", "ne", "b", true}, {int32(1), "ne", int32(0), true},
		{false, "ne", int32(0), false}, {int32(0), "eq", "0", false}, {"1", "gt", "0", false},
		{nil, "ne", false, false}, {nil, "eq", nil, false}, {[]int{}, "eq", []int{}, false},
		{int32(1), "unknown", int32(1), false},
	} {
		if got := matchesValue(tc.input, tc.op, tc.operand); got != tc.want {
			t.Fatalf("%+v: %v", tc, got)
		}
	}
	binary := interpretation{Mode: "all", Terms: []ruleTerm{{"x", "ne", 0}}}
	if binary.valid(map[string]string{"x": "x"}) {
		t.Fatal("typed extension leaked into binary rules")
	}
}
