package a2a

import (
	"bytes"
	"context"
	"encoding/json"
	"iter"
	"log/slog"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	sdk "github.com/a2aproject/a2a-go/v2/a2a"
	a2apb "github.com/a2aproject/a2a-go/v2/a2apb/v1"
	"github.com/a2aproject/a2a-go/v2/a2apb/v1/pbconv"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/grauwolf32/contractor/internal/helpers/requestid"
	"github.com/grauwolf32/contractor/internal/planner"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

func TestNativeDispatchEvidence(t *testing.T) {
	for _, tc := range []struct {
		name, phase, status, acceptance, code string
		retryable                             bool
		sends, executions                     int64
	}{
		{"invalid principal", "build", "Unauthenticated", "not_sent", "invalid_worker_handle", false, 0, 0},
		{"expired", "build", "DeadlineExceeded", "not_sent", "worker_deadline_exceeded", true, 0, 0},
		{"wrong peer", "connect", "Unauthenticated", "not_sent", "invalid_worker_handle", false, 0, 0},
		{"permission denied", "send_message", "PermissionDenied", "rejected", "invalid_worker_handle", false, 1, 0},
		{"lost reply", "send_message", "Unavailable", "unknown", "worker_unavailable", true, 1, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var sends, executions, other atomic.Int64
			executor := a2asrv.AgentExecutorFunc(func(_ context.Context, _ *a2asrv.ExecutorContext) iter.Seq2[sdk.Event, error] {
				return func(yield func(sdk.Event, error) bool) {
					executions.Add(1)
					yield(resultMessage(successResult()), nil)
				}
			})
			intercept := func(ctx context.Context, request any, info *grpc.UnaryServerInfo, next grpc.UnaryHandler) (any, error) {
				if info.FullMethod != a2apb.A2AService_SendMessage_FullMethodName {
					other.Add(1)
					return nil, status.Error(codes.Internal, "unexpected RPC")
				}
				sends.Add(1)
				if tc.name == "permission denied" {
					return nil, status.Error(codes.PermissionDenied, "private-status-text")
				}
				// Run the real SDK executor, then discard its reply including any Task identity.
				if _, err := next(ctx, request); err != nil {
					return nil, err
				}
				return nil, status.Error(codes.Unavailable, "private-status-text")
			}
			invoker, handle, _ := nativeSDK(t, executor, grpc.ChainUnaryInterceptor(intercept))
			var buf bytes.Buffer
			invoker.logger = slog.New(slog.NewJSONHandler(&buf, nil))
			ctx := requestid.With(t.Context(), "dispatch-1")
			switch tc.name {
			case "invalid principal":
				handle.RuntimeAgentID = "private-invalid-principal"
			case "expired":
				var cancel context.CancelFunc
				ctx, cancel = context.WithDeadline(ctx, time.Unix(1, 0))
				defer cancel()
			case "wrong peer":
				handle.RuntimeAgentID = strings.Repeat("0", 64)
			}
			req := stageRequest()
			req.Instructions = "private-instructions"
			_, err := invoker.Invoke(ctx, "builder", handle, req)
			failure := planner.FailureFrom(err)
			if err == nil || failure.Code != tc.code || failure.Retryable != tc.retryable || sends.Load() != tc.sends || executions.Load() != tc.executions || other.Load() != 0 {
				t.Fatalf("failure=%+v sends=%d executions=%d other=%d", failure, sends.Load(), executions.Load(), other.Load())
			}
			var log map[string]any
			if err := json.Unmarshal(buf.Bytes(), &log); err != nil || log["request_id"] != "dispatch-1" || log["allocation_id"] != handle.AllocationID || log["phase"] != tc.phase || log["grpc_status"] != tc.status || log["acceptance"] != tc.acceptance || log["code"] != tc.code {
				t.Fatalf("diagnostic: %v %v", log, err)
			}
			for _, secret := range []string{"private-", "127.0.0.1", handle.RuntimeAgentID, "worker-invocation-1"} {
				if strings.Contains(buf.String(), secret) {
					t.Fatal("diagnostic leaked payload, principal, status detail or endpoint")
				}
			}
		})
	}
}

func TestNativeTransientPollKeepsTaskAndTenant(t *testing.T) {
	terminal, err := pbconv.ToProtoTask(&sdk.Task{ID: "task-1", ContextID: "context-1", Status: sdk.TaskStatus{State: sdk.TaskStateCompleted, Message: resultMessage(successResult())}})
	if err != nil {
		t.Fatal(err)
	}
	var sends, polls, cancels atomic.Int64
	intercept := func(ctx context.Context, request any, info *grpc.UnaryServerInfo, next grpc.UnaryHandler) (any, error) {
		switch r := request.(type) {
		case *a2apb.SendMessageRequest:
			sends.Add(1)
			return workingReply(), nil
		case *a2apb.GetTaskRequest:
			if r.Tenant != "allocation-1" || r.Id != "task-1" {
				return nil, status.Error(codes.InvalidArgument, "changed correlation")
			}
			if polls.Add(1) == 1 {
				return nil, status.Error(codes.Unavailable, "lost read")
			}
			return terminal, nil
		default:
			cancels.Add(1)
			return nil, status.Error(codes.Internal, "unexpected RPC")
		}
	}
	invoker, handle, ids := nativeSDK(t, nil, grpc.ChainUnaryInterceptor(intercept))
	invoker.wait = func(ctx context.Context, _ time.Duration) error { return ctx.Err() }
	result, err := invoker.Invoke(t.Context(), "builder", handle, stageRequest())
	if err != nil || !reflect.DeepEqual(result, successResult()) || sends.Load() != 1 || polls.Load() != 2 || cancels.Load() != 0 {
		t.Fatalf("err=%v sends=%d polls=%d cancels=%d", err, sends.Load(), polls.Load(), cancels.Load())
	}
	if len(ids) != 3 {
		t.Fatalf("got %d correlated RPCs", len(ids))
	}
	if id := <-ids; !requestid.Valid(id) || <-ids != id || <-ids != id {
		t.Fatal("polls lost invocation correlation")
	}
}

func workingReply() *a2apb.SendMessageResponse {
	task := &a2apb.Task{Id: "task-1", ContextId: "context-1", Status: &a2apb.TaskStatus{State: a2apb.TaskState_TASK_STATE_WORKING}}
	return &a2apb.SendMessageResponse{Payload: &a2apb.SendMessageResponse_Task{Task: task}}
}

// Both tenants deliberately use the same Task ID. Hold the second between
// polls until the first has returned, including cancellation and cleanup.
func TestNativeCancellationLeavesSiblingChannelAndTaskIntact(t *testing.T) {
	ctx, stop := context.WithTimeout(t.Context(), 10*time.Second)
	defer stop()
	stats := &connectionStats{ended: make(chan struct{}, 4)}
	terminal, err := pbconv.ToProtoTask(&sdk.Task{ID: "task-1", ContextID: "context-1", Status: sdk.TaskStatus{State: sdk.TaskStateCompleted, Message: resultMessage(successResult())}})
	if err != nil {
		t.Fatal(err)
	}
	var sends, cancels, polls atomic.Int64
	intercept := func(_ context.Context, request any, _ *grpc.UnaryServerInfo, _ grpc.UnaryHandler) (any, error) {
		switch r := request.(type) {
		case *a2apb.SendMessageRequest:
			sends.Add(1)
			return workingReply(), nil
		case *a2apb.GetTaskRequest:
			polls.Add(1)
			if r.Tenant == "allocation-2" && r.Id == "task-1" {
				return terminal, nil
			}
		case *a2apb.CancelTaskRequest:
			cancels.Add(1)
			if r.Tenant == "allocation-1" && r.Id == "task-1" {
				return nil, status.Error(codes.Unavailable, "private-cancel-error")
			}
		}
		t.Error("cross-tenant request")
		return nil, status.Error(codes.InvalidArgument, "wrong task")
	}
	invoker, first, _ := nativeSDK(t, nil, grpc.ChainUnaryInterceptor(intercept), grpc.StatsHandler(stats))
	second := first.Clone()
	second.AllocationID = "allocation-2"
	second.AgentCard["supportedInterfaces"].([]any)[0].(map[string]any)["tenant"] = second.AllocationID
	var logs bytes.Buffer
	invoker.logger = slog.New(slog.NewJSONHandler(&logs, nil))
	started := make(chan struct{}, 2)
	resume := make(chan struct{})
	invoker.wait = func(ctx context.Context, _ time.Duration) error {
		started <- struct{}{}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-resume:
			return nil
		}
	}
	cancelled, cancel := context.WithCancel(ctx)
	defer cancel()
	finished := make(chan error, 2)
	go func() { _, err := invoker.Invoke(cancelled, "builder", first, stageRequest()); finished <- err }()
	go func() { _, err := invoker.Invoke(ctx, "builder", second, stageRequest()); finished <- err }()
	for range 2 {
		select {
		case <-started:
		case <-ctx.Done():
			t.Fatal("both tasks did not start")
		}
	}
	cancel()
	assertPlannerCode(t, <-finished, "planner_cancelled")
	close(resume)
	if err := <-finished; err != nil {
		t.Fatal(err)
	}
	if sends.Load() != 2 || cancels.Load() != 1 || polls.Load() != 1 || stats.opened.Load() != 1 {
		t.Fatalf("sends=%d cancels=%d polls=%d channels=%d", sends.Load(), cancels.Load(), polls.Load(), stats.opened.Load())
	}
	var log map[string]any
	if err := json.Unmarshal(logs.Bytes(), &log); err != nil || log["phase"] != "poll_wait" || log["acceptance"] != "accepted" || log["cancel_status"] != "Unavailable" || strings.Contains(logs.String(), "private-cancel-error") {
		t.Fatalf("cancellation obscured the dispatch diagnostic: %v %v", log, err)
	}
	select {
	case <-stats.ended:
	case <-ctx.Done():
		t.Fatal("channel outlived both invocations")
	}
}
