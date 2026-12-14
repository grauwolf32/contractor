package controlplane

import (
	"context"
	"errors"
	"log/slog"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/requestid"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// One synchronous lifecycle call owns one record. Cleanup calls always start
// fresh, even when they share the allocation and the caller's context.
type lifecycleAttempt struct {
	operation, phase, requestID string
	grpcStatus, acceptance      string
}

func newLifecycleAttempt(ctx context.Context, operation string) lifecycleAttempt {
	return lifecycleAttempt{
		operation: operation, phase: "validation", requestID: requestid.Ensure(ctx),
		grpcStatus: "none", acceptance: "not_sent",
	}
}

// Only the Runtime's explicit, correlated pre-dispatch refusals establish
// rejection. Some other domain errors can occur after the operation ran.
func (a *lifecycleAttempt) invokeError(err error) error {
	st, ok := status.FromError(err)
	if !ok {
		a.grpcStatus = codes.Unknown.String()
		return errors.New("Runtime RPC failed")
	}
	code := st.Code()
	a.grpcStatus = boundedLifecycleStatus(code)
	failure, id := decodeLifecycleStatus(st)
	if id == a.requestID && ((code == codes.InvalidArgument && failure.Code == "invalid_request" && !failure.Retryable) ||
		(code == codes.ResourceExhausted && failure.Code == "control_rpc_capacity" && failure.Retryable)) {
		a.acceptance = "rejected"
	}
	return failure
}

func boundedLifecycleStatus(code codes.Code) string {
	if code > codes.Unauthenticated {
		return codes.Unknown.String()
	}
	return code.String()
}

func (a lifecycleAttempt) logFailure(ctx context.Context, logger *slog.Logger, grant AllocationGrant, err error) {
	if err == nil {
		return
	}
	if logger == nil {
		logger = slog.Default()
	}
	if a.grpcStatus == "none" {
		switch {
		case errors.Is(err, context.Canceled):
			a.grpcStatus = codes.Canceled.String()
		case errors.Is(err, context.DeadlineExceeded):
			a.grpcStatus = codes.DeadlineExceeded.String()
		}
	}
	safeID := func(id string) string {
		if contracts.ValidResourceID(id) {
			return id
		}
		return ""
	}
	logger.WarnContext(ctx, "Runtime lifecycle call failed",
		"request_id", a.requestID, "allocation_id", safeID(grant.AllocationID),
		"runtime_instance_id", safeID(grant.RuntimeInstanceID), "operation", a.operation,
		"phase", a.phase, "grpc_status", a.grpcStatus, "acceptance", a.acceptance)
}

func (c *RuntimeBatchController) beforeRPCFailure(ctx context.Context, grant AllocationGrant, operation, phase string, err error) {
	a := newLifecycleAttempt(ctx, operation)
	a.phase = phase
	a.logFailure(ctx, c.logger, grant, err)
}
