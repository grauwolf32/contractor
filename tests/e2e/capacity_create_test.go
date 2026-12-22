//go:build e2e

package e2e

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
)

func checkCapacityCreateResponses(t *testing.T) {
	const key = "capacity-test"
	const body = `{"workflow":"fixture@1"}`
	for _, tc := range []struct {
		name      string
		wantCalls int32
		wantErr   string
	}{
		{"transient then lost acceptance", 3, ""},
		{"permanent", 1, "invalid_request"},
		{"malformed", 1, "invalid error"},
		{"nested", 1, "invalid error"},
		{"retry exhausted", 3, "could not reconcile"},
		{"missing replay", 3, "missing replay"},
		{"cancelled", 1, "context canceled"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				step := calls.Add(1)
				raw, err := io.ReadAll(r.Body)
				if err != nil || string(raw) != body || r.Header.Get("Idempotency-Key") != key || r.Method != "POST" || r.URL.Path != "/v1/runs" {
					t.Error("create request changed across attempts")
				}
				w.Header().Set("Content-Type", "application/json")
				switch tc.name {
				case "malformed":
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, `{"retryable":true`)
					return
				case "nested":
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, `{"error":{"code":"storage_transaction_conflict","retryable":true}}`)
					return
				case "permanent":
					w.WriteHeader(http.StatusBadRequest)
					_ = json.NewEncoder(w).Encode(publicapi.Error{Code: "invalid_request", Message: "invalid", RequestId: "request_test"})
					return
				case "cancelled":
					cancel()
					return
				}
				if step == 1 || tc.name == "retry exhausted" {
					w.Header().Set("Retry-After", "0")
					w.WriteHeader(http.StatusServiceUnavailable)
					_ = json.NewEncoder(w).Encode(publicapi.Error{Code: "storage_transaction_conflict", Message: "retry", RequestId: "request_test", Retryable: true})
					return
				}
				if step == 3 && tc.name != "missing replay" {
					w.Header().Set("Idempotency-Replayed", "true")
				}
				w.WriteHeader(http.StatusAccepted)
				_, _ = io.WriteString(w, `{"runId":"accepted-once"}`)
			}))
			defer server.Close()
			id, err := submitCapacityRun(ctx, poolSpec{baseURL: server.URL, client: server.Client()}, key, []byte(body), true)
			if calls.Load() != tc.wantCalls {
				t.Fatalf("calls=%d, want %d", calls.Load(), tc.wantCalls)
			}
			if tc.wantErr == "" {
				if err != nil || id != "accepted-once" {
					t.Fatalf("create=%q, %v", id, err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tc.wantErr) || id != "" {
				t.Fatalf("create=%q, %v, want %q", id, err, tc.wantErr)
			}
		})
	}
}
