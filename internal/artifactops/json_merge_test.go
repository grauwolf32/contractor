package artifactops

import (
	"context"
	"errors"
	"strings"
	"testing"
)

func TestStructuredDocumentEdits(t *testing.T) {
	input := func(s string) Input { return doc("application/json", s) }
	merge := func(base, left, right string) ([]byte, error) {
		return MergeJSON(t.Context(), input(base), input(left), input(right))
	}
	for _, tc := range []struct{ name, base, left, right, want string }{
		{"independent on one line", `{"name":"A","count":1}`, `{"name":"B","count":1}`, `{"name":"A","count":2}`, `{"count":2,"name":"B"}` + "\n"},
		{"nested changes", `{"cfg":{"a":1,"b":2}}`, `{"cfg":{"a":0,"b":2}}`, `{"cfg":{"a":1,"b":3}}`, `{"cfg":{"a":0,"b":3}}` + "\n"},
		{"both delete", `{"a":1}`, " { }\r\n", `{}`, " { }\r\n"},
		{"delete null", `{"a":null}`, `{"a":null,"b":null}`, `{}`, `{"b":null}` + "\n"},
		{"null value and deletion", `{"a":1,"b":2}`, `{"a":1}`, `{"a":null,"b":2}`, `{"a":null}` + "\n"},
		{"same addition", `{}`, `{ "b": [null, 1] }`, `{"b":[null,1]}`, `{ "b": [null, 1] }`},
		{"matching objects ignore key order", `{}`, `{"v":{"y":2,"x":1}}`, `{"v":{"x":1,"y":2}}`, `{"v":{"y":2,"x":1}}`},
		{"preserve number tokens", `{}`, `{"v":9007199254740993}`, `{"x":1.00e+1234}`, `{"v":9007199254740993,"x":1.00e+1234}` + "\n"},
		{"array replacement", `{"v":[1]}`, `{"v":[1],"name":"new"}`, `{"v":[2]}`, `{"name":"new","v":[2]}` + "\n"},
		{"decoded keys", `{"a":1}`, `{"a":1,"z":0}`, `{"\u0061":2}`, `{"a":2,"z":0}` + "\n"},
		{"left deletion kept", `{"a":1}`, `{}`, `{"a":1,"b":2}`, `{"b":2}` + "\n"},
		{"type change", `{"a":1}`, `{"a":1}`, `{"a":{"k":2}}`, `{"a":{"k":2}}` + "\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for range 3 {
				got, err := merge(tc.base, tc.left, tc.right)
				if err != nil || string(got) != tc.want {
					t.Fatalf("got %q, want %q: %v", got, tc.want, err)
				}
			}
		})
	}
	for _, tc := range []struct{ name, base, left, right string }{
		{"different edits", `{"v":0}`, `{"v":1}`, `{"v":2}`},
		{"no shared object", `{}`, `{"a":{"x":1}}`, `{"a":{"y":2}}`},
		{"delete versus null", `{"v":0}`, `{}`, `{"v":null}`},
		{"delete versus nested edit", `{"a":{"v":1}}`, `{"a":{"v":2}}`, `{}`},
		{"arrays are atomic", `{"a":[1,2]}`, `{"a":[3,2]}`, `{"a":[1,4]}`},
		{"type and value", `{"SECRET":1}`, `{"SECRET":2}`, `{"SECRET":{"x":0}}`},
		{"numeric spelling", `{}`, `{"a":1}`, `{"a":1.0}`},
		{"large numbers", `{}`, `{"a":9007199254740992}`, `{"a":9007199254740993}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, order := range [][2]string{{tc.left, tc.right}, {tc.right, tc.left}} {
				got, err := merge(tc.base, order[0], order[1])
				if got != nil || !errors.Is(err, ErrJSONMergeConflict) || strings.Contains(err.Error(), "SECRET") {
					t.Fatalf("unexpected result %q: %v", got, err)
				}
			}
		})
	}
	reject := func(base, left, right string) {
		t.Helper()
		got, err := merge(base, left, right)
		if got != nil || err == nil || errors.Is(err, ErrJSONMergeConflict) || strings.Contains(err.Error(), "SECRET") {
			t.Fatalf("invalid result of size %d: %v", len(got), err)
		}
	}
	for _, bad := range []string{"", "[]", "null", "1", "\xff", `{"x":"\uD800"}`, `{"SECRET":1,"\u0053ECRET":2}`, `{}{}`, `{"a":}`} {
		reject(bad, "{}", "{}")
		reject("{}", bad, "{}")
		reject("{}", "{}", bad)
	}
	empty := input("{}")
	if out, err := MergeJSON(t.Context(), empty, empty, doc("application/yaml", "{}")); err == nil || out != nil {
		t.Fatal("accepted YAML")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := MergeJSON(ctx, empty, empty, empty); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	t.Run("limits", func(t *testing.T) {
		for _, atLimit := range []string{"{}" + strings.Repeat(" ", MaxDocumentBytes-2), "{}" + strings.Repeat("\n", maxDocumentLines), `{"a":` + strings.Repeat("[", maxSyntaxDepth-2) + "0" + strings.Repeat("]", maxSyntaxDepth-2) + "}"} {
			if out, err := merge("{}", atLimit, "{}"); err != nil || string(out) != atLimit {
				t.Fatal("at limit", err)
			}
		}
		reject("{}", "{}", "{}"+strings.Repeat(" ", MaxDocumentBytes-1))
		reject("{}", "{}", "{}"+strings.Repeat("\n", maxDocumentLines+1))
		reject("{}", "{}", `{"a":`+strings.Repeat("[", maxSyntaxDepth-1)+"0"+strings.Repeat("]", maxSyntaxDepth-1)+"}")
		large := strings.Repeat("x", MaxDocumentBytes/2)
		reject("{}", `{"a":"`+large+`"}`, `{"b":"`+large+`"}`)
		array := func(key string, n int) string { return `{"` + key + `":[` + strings.Repeat("1,", n-1) + "1]}" }
		if _, err := merge("{}", array("a", maxSyntaxNodes-3), "{}"); err != nil {
			t.Fatal("at node limit", err)
		}
		reject("{}", array("a", maxSyntaxNodes-2), "{}")
		reject("{}", array("a", maxSyntaxNodes/2), array("b", maxSyntaxNodes/2))
	})
}
