package transform

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/operations"
)

func TestSharedPostgresResearchInput(t *testing.T) {
	var defs map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &defs); err != nil {
		t.Fatal(err)
	}
	const ref = contracts.ParameterToArtifact
	const key = contracts.ParameterArtifactArgument
	const exact = " \n{ \"items\": [1.2300, -0, 1e+60, \"é\\u0061\"] }\t"
	boundary := exact + strings.Repeat(" ", artifactops.MaxParameterJSONBytes-len(exact))
	for _, tc := range []struct {
		name, input string
		valid       bool
	}{
		{"empty-list", "[]", true},
		{"byte-limit", boundary, true},
		{"too-large", boundary + " ", false},
		{"scalar", "false", false},
		{"duplicate", `[{"item":1,"item":2}]`, false},
		{"trailing", "[] []", false},
		{"malformed", "[1,]", false},
		{"surrogate", `["\ud800"]`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			registry, call, runs, store := owned(t, ref, defs[ref], map[string]artifacts.Payload{key: payload("application/json", tc.input)}, true)
			target := contracts.ArtifactRef{Namespace: "handoff", Name: key}
			if len(call.Inputs) != 0 || len(call.Outputs) != 1 || call.Outputs[key] != target {
				t.Fatal("unexpected research handoff shape")
			}
			first, err := registry.Run(ctx, ref, call)
			if !tc.valid {
				var failure *operations.Failure
				if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
					t.Fatalf("expected a permanent rejection, got %v", err)
				}
				if _, err := store.Metadata(ctx, target); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatalf("unexpected handoff: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			pin := first.Artifacts[key]
			again, err := registry.Run(ctx, ref, call)
			if err != nil || len(first.Artifacts) != 1 || !pin.SameExact(again.Artifacts[key]) {
				t.Fatalf("handoff replay changed the exact revision: %v", err)
			}
			if err := runs.ReleaseRunClaim(ctx, call.RunID, call.ClaimID); err != nil {
				t.Fatal(err)
			}
			if _, err := registry.Run(ctx, ref, call); err == nil {
				t.Fatal("replayed after losing the claim")
			}
			stored, err := store.Read(ctx, target)
			if err != nil || !stored.Ref.SameExact(pin) || stored.Payload.MediaType != "application/json" || string(stored.Payload.Data) != tc.input {
				t.Fatalf("changed the original collected bytes or binding: %v", err)
			}
		})
	}
	t.Run("custom declared parameter", func(t *testing.T) {
		doc := strings.Replace(defs[ref], "collected: {required: true}", "payload: {required: true}", 1)
		doc = strings.Replace(doc, "source: parameter, name: collected", "source: parameter, name: payload", 1)
		if strings.Contains(doc, "source: parameter, name: collected") || doc == defs[ref] {
			t.Fatal("fixture drift")
		}
		registry, call, _, store := owned(t, ref, doc, map[string]artifacts.Payload{key: payload("application/json", exact)}, true)
		result, err := registry.Run(t.Context(), ref, call)
		if err != nil {
			t.Fatal(err)
		}
		saved, err := store.Read(t.Context(), result.Artifacts[key])
		if err != nil || string(saved.Payload.Data) != exact {
			t.Fatalf("unexpected JSON output: %v", err)
		}
	})
	t.Run("fences", func(t *testing.T) {
		ctx := t.Context()
		registry, call, _, store := owned(t, ref, defs[ref], map[string]artifacts.Payload{key: payload("application/json", exact)}, true)
		target := call.Outputs[key]
		forged := call
		forged.Arguments = map[string]any{key: "{}"}
		if _, err := registry.Run(ctx, ref, forged); err == nil {
			t.Fatal("accepted a changed parameter")
		}
		forged = call
		forged.Outputs = map[string]contracts.ArtifactRef{key: {Namespace: "other", Name: key}}
		if _, err := registry.Run(ctx, ref, forged); err == nil {
			t.Fatal("accepted a different destination")
		}
		canceled, cancel := context.WithCancel(ctx)
		cancel()
		if _, err := registry.Run(canceled, ref, call); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancel: %v", err)
		}
		expired, release := context.WithDeadline(ctx, time.Time{})
		defer release()
		if _, err := registry.Run(expired, ref, call); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("deadline: %v", err)
		}
		if _, err := store.Metadata(ctx, target); !errors.Is(err, artifacts.ErrArtifactNotFound) {
			t.Fatalf("unexpected handoff: %v", err)
		}
		if _, err := store.Write(ctx, target, payload("application/json", "{}"), nil); err != nil {
			t.Fatal(err)
		}
		var failure *operations.Failure
		if _, err := registry.Run(ctx, ref, call); !errors.As(err, &failure) || failure.Retryable || failure.Code != "conflict" {
			t.Fatalf("expected permanent conflict: %v", err)
		}
	})
}
