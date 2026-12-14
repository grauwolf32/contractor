package controlplane

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"github.com/grauwolf32/contractor/internal/helpers/requestid"
	"github.com/grauwolf32/contractor/internal/runtimewire"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
)

func TestRuntimeLifecycleDiagnostics(t *testing.T) {
	for _, tc := range []struct {
		name    string
		failure bool
	}{{"prepare and cleanup", true}, {"release alone", false}} {
		t.Run(tc.name, func(t *testing.T) {
			var logs bytes.Buffer
			logger := slog.New(slog.NewJSONHandler(&logs, nil))
			template := testTemplate(t)
			var mu sync.Mutex
			var calls []string
			ids := map[string]string{}
			server := newRuntimeFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var in control.PrepareAllocationRequest
				if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
					t.Error(err)
					return
				}
				_ = json.NewEncoder(w).Encode(control.PrepareAllocationResponse{
					APIVersion: contracts.APIVersion,
					WorkerHandle: contracts.WorkerHandle{
						AllocationID: in.Spec.AllocationID, AgentTemplateRef: template.Ref, WorkerRuntimeRef: template.Runtime, LeaseExpiresAt: in.Spec.LeaseExpiresAt,
						AgentCard: testAgentCard("builder", in.Spec.AllocationID, serverURL(r)),
					},
				})
			}), func(f *runtimeFixture) {
				f.fault = func(ctx context.Context, op string) error {
					mu.Lock()
					defer mu.Unlock()
					calls = append(calls, op)
					values := metadata.ValueFromIncomingContext(ctx, "x-request-id")
					if len(values) != 1 {
						t.Errorf("request ID count: %d", len(values))
						return status.Error(codes.Internal, "fixture missing correlation")
					}
					ids[op] = values[0]
					switch op {
					case "prepare":
						if tc.failure {
							return status.Error(codes.Unavailable, "private-fault")
						}
						return nil
					case "abort":
						return runtimewire.Error(requestid.With(ctx, ids[op]), codes.InvalidArgument, "invalid_request", false)
					default:
						return status.Error(codes.DeadlineExceeded, "private-cleanup")
					}
				}
			})
			clock := newTestClock()
			registry := newTestRegistry(t, clock)
			reg := testRegistration("runtime-1")
			reg.ControlURL, reg.A2AURL = server.URL, server.URL
			principal := testPrincipal("a")
			principal.RuntimeAgentID = fixturePrincipal(server.URL)
			registerReadyAs(t, registry, principal, reg)
			rs, err := registry.ReserveAll(ReservationRequest{RunID: "run-1", StageExecutionID: "stage-1", Bindings: []BindingRequirement{testBinding(t, "builder", "builder", template)}})
			if err != nil {
				t.Fatal(err)
			}
			client, err := NewRuntimeControlClient(server.Client())
			if err != nil {
				t.Fatal(err)
			}
			client.grantReader = registry
			client.logger = logger
			controller, err := NewRuntimeBatchController(client, registry, RuntimeBatchOptions{Logger: logger, PrepareTimeout: time.Minute, CleanupTimeout: time.Minute})
			if err != nil {
				t.Fatal(err)
			}
			ctx := requestid.With(t.Context(), "scheduler-1")
			_, err = controller.PrepareAll(ctx, rs, testWorkerExecutionSettings(t, testRuntimeSettings(), "builder"))
			wantCalls := []string{"prepare", "abort", "release"}
			want := []string{"prepare invoke Unavailable unknown", "abort invoke InvalidArgument rejected", "release invoke DeadlineExceeded unknown"}
			if tc.failure {
				var api *RuntimeAPIError
				if !errors.As(err, &api) || api.RPCStatus != codes.Unavailable || !api.Retryable {
					t.Fatalf("first failure = %v", err)
				}
			} else {
				if err != nil {
					t.Fatal(err)
				}
				if logs.Len() != 0 {
					t.Fatal("successful preparation emitted a warning")
				}
				if err := controller.ReleaseAll(ctx, rs); err == nil {
					t.Fatal("lost release should remain pending")
				}
				wantCalls = []string{"prepare", "release"}
				want = want[2:]
			}
			if _, err := registry.HeartbeatAuthenticated(principal.RuntimeAgentID, heartbeat(reg.InstanceID, 3, 2)); err != nil {
				t.Fatal(err)
			}
			if _, err := registry.GetGrant(rs[0].Grant.AllocationID); err != nil {
				t.Fatalf("lost live grant: %v", err)
			}
			mu.Lock()
			defer mu.Unlock()
			if !slices.Equal(calls, wantCalls) {
				t.Fatalf("calls = %v", calls)
			}
			if ids["prepare"] != "scheduler-1" {
				t.Fatal("request ID not propagated")
			}
			checkLifecycleLog(t, &logs, rs[0].Grant, ids, want)
		})
	}
}

func checkLifecycleLog(t *testing.T, logs *bytes.Buffer, grant AllocationGrant, ids map[string]string, want []string) {
	t.Helper()
	for _, raw := range []string{"private-", "recognizable-runtime-secret", "https://", "127.0.0.1", "invalid_request"} {
		if strings.Contains(logs.String(), raw) {
			t.Fatal("non-diagnostic content in operator log")
		}
	}
	var got []string
	dec := json.NewDecoder(logs)
	for dec.More() {
		var row map[string]string
		if err := dec.Decode(&row); err != nil {
			t.Fatal(err)
		}
		op := row["operation"]
		if row["allocation_id"] != grant.AllocationID || row["runtime_instance_id"] != grant.RuntimeInstanceID || !requestid.Valid(row["request_id"]) || ids != nil && row["request_id"] != ids[op] {
			t.Fatalf("wrong correlation for %s", op)
		}
		got = append(got, strings.Join([]string{op, row["phase"], row["grpc_status"], row["acceptance"]}, " "))
	}
	if !slices.Equal(got, want) {
		t.Fatalf("diagnostics = %v, want %v", got, want)
	}
}

func TestRuntimeLifecycleDiagnosticsLocalAndReplyFailures(t *testing.T) {
	var logs bytes.Buffer
	server := newRuntimeFixture(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		// A transport success with an invalid domain response.
		_, _ = w.Write([]byte("private-bad-response"))
	}))
	client, err := NewRuntimeControlClient(server.Client())
	if err != nil {
		t.Fatal(err)
	}
	client.logger = slog.New(slog.NewJSONHandler(&logs, nil))
	ctx := requestid.With(t.Context(), "private-injected\nheader")
	deadline := time.Now().Add(time.Minute)
	r := testReservation("allocation_1", "builder", server.URL, server.URL, testTemplate(t), deadline)
	settings := testWorkerExecutionSettings(t, testRuntimeSettings(), "builder")["builder"]
	if _, err := client.Finalize(ctx, r, "finalization_1", deadline); err == nil {
		t.Fatal("accepted malformed reply")
	}
	_, err = client.Finalize(ctx, r, "", deadline)
	if err == nil {
		t.Fatal("invalid request reached the peer")
	}
	client.grantReader = &projectionGrantReader{}
	if _, err := client.Prepare(ctx, r, settings); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("grant error = %v", err)
	}
	client.grantReader = &projectionGrantReader{grant: r.Grant}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := client.Prepare(cancelled, r, settings); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation = %v", err)
	}
	client.Close()
	if err := client.Release(ctx, r); err == nil {
		t.Fatal("closed channels accepted a call")
	}
	checkLifecycleLog(t, &logs, r.Grant, nil, []string{
		"finalize decode OK unknown",
		"finalize validation none not_sent",
		"prepare lease none not_sent",
		"prepare admission Canceled not_sent",
		"release channel none not_sent",
	})
}

func TestRuntimeLifecycleDiagnosticsOnlyCorrelatedRejections(t *testing.T) {
	if boundedLifecycleStatus(codes.Code(12345)) != "Unknown" {
		t.Fatal("unbounded gRPC status")
	}
	ctx := requestid.With(t.Context(), "test-request")
	other := requestid.With(t.Context(), "other-request")
	for _, tc := range []struct {
		err  error
		want string
	}{
		{runtimewire.Error(ctx, codes.ResourceExhausted, "control_rpc_capacity", true), "rejected"},
		{runtimewire.Error(other, codes.InvalidArgument, "invalid_request", false), "unknown"},
		{runtimewire.Error(ctx, codes.InvalidArgument, "invalid_request", true), "unknown"},
		{runtimewire.Error(ctx, codes.ResourceExhausted, "response_too_large", false), "unknown"},
		{status.Error(codes.InvalidArgument, "invalid_request"), "unknown"},
	} {
		a := newLifecycleAttempt(ctx, "prepare")
		a.acceptance = "unknown"
		var failure *RuntimeAPIError
		if !errors.As(a.invokeError(tc.err), &failure) || a.acceptance != tc.want {
			t.Fatalf("acceptance = %s, want %s", a.acceptance, tc.want)
		}
	}
}

func TestRuntimeLifecycleDiagnosticsLeaseRefresh(t *testing.T) {
	clock := newTestClock()
	registry := newTestRegistry(t, clock)
	registerReady(t, registry, "runtime-1")
	rs, err := registry.ReserveAll(ReservationRequest{
		RunID: "run-lost", StageExecutionID: "stage-lost",
		Bindings: []BindingRequirement{testBinding(t, "builder", "builder", testTemplate(t))},
	})
	if err != nil {
		t.Fatal(err)
	}
	clock.Advance(61 * time.Second)
	var logs bytes.Buffer
	runtime := &recordingRuntime{}
	controller, err := NewRuntimeBatchController(runtime, registry, RuntimeBatchOptions{
		Logger: slog.New(slog.NewJSONHandler(&logs, nil)), PrepareTimeout: time.Minute, CleanupTimeout: time.Minute,
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = controller.PrepareAll(t.Context(), rs, testWorkerExecutionSettings(t, testRuntimeSettings(), "builder"))
	if !errors.Is(err, ErrAllocationLost) || len(runtime.prepared) != 0 {
		t.Fatalf("expired prepare = %v, calls = %v", err, runtime.prepared)
	}
	checkLifecycleLog(t, &logs, rs[0].Grant, nil, []string{"prepare lease none not_sent"})
}
