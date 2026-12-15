package controlplane

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type gatedPrepareRuntime struct {
	recordingRuntime
	started chan string
	replies map[string]chan error
	late    string
}

func (r *gatedPrepareRuntime) Prepare(ctx context.Context, reservation Reservation, settings runtimesettings.WorkerExecutionSettings) (contracts.WorkerHandle, error) {
	id := reservation.Grant.AllocationID
	r.started <- id
	if id == r.late {
		<-ctx.Done()
		<-r.replies[id]
		return contracts.WorkerHandle{AllocationID: id}, nil
	}
	select {
	case err := <-r.replies[id]:
		if err != nil {
			return contracts.WorkerHandle{}, err
		}
		return r.recordingRuntime.Prepare(ctx, reservation, settings)
	case <-ctx.Done():
		return contracts.WorkerHandle{}, ctx.Err()
	}
}
func prepareFixture(t *testing.T, count int) ([]Reservation, map[string]runtimesettings.WorkerExecutionSettings) {
	t.Helper()
	reservations := make([]Reservation, count)
	names := make([]string, count)
	for i := range count {
		names[i] = fmt.Sprintf("worker-%d", i)
		reservations[i] = testReservation(fmt.Sprintf("allocation_%d", i), names[i], "https://runtime.example", "https://runtime.example", testTemplate(t), time.Now().Add(time.Minute))
	}
	return reservations, testWorkerExecutionSettings(t, testRuntimeSettings(), names...)
}
func TestPrepareAllBoundsConcurrencyAndWaitsForEveryHandle(t *testing.T) {
	reservations, settings := prepareFixture(t, 6)
	runtime := &gatedPrepareRuntime{started: make(chan string, 6), replies: map[string]chan error{}}
	for _, reservation := range reservations {
		runtime.replies[reservation.Grant.AllocationID] = make(chan error, 1)
	}
	registry := &recordingAllocationRegistry{}
	controller, err := NewRuntimeBatchController(runtime, registry, RuntimeBatchOptions{PrepareTimeout: time.Minute, CleanupTimeout: time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		handles, err := controller.PrepareAll(t.Context(), reservations, settings)
		if err == nil && len(handles) != 6 {
			err = errors.New("incomplete handle set")
		}
		done <- err
	}()
	started := []string{}
	for range 4 {
		select {
		case id := <-runtime.started:
			started = append(started, id)
		case <-t.Context().Done():
			t.Fatal("preparation did not overlap")
		}
	}
	select {
	case id := <-runtime.started:
		t.Fatal("exceeded concurrency limit", id)
	default:
	}
	registry.mu.Lock()
	active := len(registry.phases)
	registry.mu.Unlock()
	if active != 0 {
		t.Fatal("active before readiness barrier")
	}
	for _, id := range started {
		runtime.replies[id] <- nil
	}
	for range 2 {
		id := <-runtime.started
		runtime.replies[id] <- nil
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}
func TestPrepareAllJoinsLateSuccessBeforeCleanup(t *testing.T) {
	reservations, settings := prepareFixture(t, 2)
	runtime := &gatedPrepareRuntime{started: make(chan string, 2), late: "allocation_1", replies: map[string]chan error{"allocation_0": make(chan error, 1), "allocation_1": make(chan error, 1)}}
	registry := &recordingAllocationRegistry{}
	controller, err := NewRuntimeBatchController(runtime, registry, RuntimeBatchOptions{PrepareTimeout: time.Minute, CleanupTimeout: time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { _, err := controller.PrepareAll(t.Context(), reservations, settings); done <- err }()
	<-runtime.started
	<-runtime.started
	failure := errors.New("prepare failed")
	runtime.replies["allocation_0"] <- failure
	select {
	case <-done:
		t.Fatal("returned before late call joined")
	default:
	}
	runtime.replies["allocation_1"] <- nil
	if err := <-done; !errors.Is(err, failure) {
		t.Fatal(err)
	}
	for _, phase := range registry.phases {
		if phase.phase == AllocationActive {
			t.Fatal("late success promoted active")
		}
	}
	if len(registry.fenced) != 2 || len(registry.released) != 2 {
		t.Fatal("batch not cleaned")
	}
}

type delayedPrepareRuntime struct{ recordingRuntime }

func (r *delayedPrepareRuntime) Prepare(ctx context.Context, reservation Reservation, settings runtimesettings.WorkerExecutionSettings) (contracts.WorkerHandle, error) {
	timer := time.NewTimer(5 * time.Millisecond)
	defer timer.Stop()
	select {
	case <-timer.C:
		return r.recordingRuntime.Prepare(ctx, reservation, settings)
	case <-ctx.Done():
		return contracts.WorkerHandle{}, ctx.Err()
	}
}

// Timing is a diagnostic workload, never a correctness assertion. The channel
// tests above prove overlap, admission bounds and cleanup independently of clocks.
func BenchmarkRuntimeBatchPrepare(b *testing.B) {
	reservations := make([]Reservation, 4)
	settings := make(map[string]runtimesettings.WorkerExecutionSettings)
	for i := range reservations {
		name := fmt.Sprintf("worker-%d", i)
		reservations[i].Grant.AllocationID = name
		reservations[i].Grant.LogicalAgentName = name
		settings[name] = runtimesettings.WorkerExecutionSettings{}
	}
	for b.Loop() {
		controller, err := NewRuntimeBatchController(&delayedPrepareRuntime{}, &recordingAllocationRegistry{}, RuntimeBatchOptions{PrepareTimeout: time.Minute, CleanupTimeout: time.Minute})
		if err != nil {
			b.Fatal(err)
		}
		if _, err := controller.PrepareAll(b.Context(), reservations, settings); err != nil {
			b.Fatal(err)
		}
	}
}

func TestPrepareAllDoesNotClassifyPermanentFailureAsCallerCancellation(t *testing.T) {
	reservations, settings := prepareFixture(t, 2)
	runtime := &gatedPrepareRuntime{started: make(chan string, 2), replies: map[string]chan error{"allocation_0": make(chan error, 1), "allocation_1": make(chan error, 1)}}
	controller, err := NewRuntimeBatchController(runtime, &recordingAllocationRegistry{}, RuntimeBatchOptions{PrepareTimeout: time.Minute, CleanupTimeout: time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { _, err := controller.PrepareAll(t.Context(), reservations, settings); done <- err }()
	<-runtime.started
	<-runtime.started
	permanent := errors.New("permanent preparation rejection")
	runtime.replies["allocation_1"] <- permanent
	err = <-done
	if !errors.Is(err, permanent) || errors.Is(err, context.Canceled) {
		t.Fatalf("batch changed failure classification: %v", err)
	}
}

func TestPrepareAllPreservesActualCallerCancellation(t *testing.T) {
	reservations, settings := prepareFixture(t, 2)
	runtime := &gatedPrepareRuntime{started: make(chan string, 2), replies: map[string]chan error{"allocation_0": make(chan error, 1), "allocation_1": make(chan error, 1)}}
	registry := &recordingAllocationRegistry{}
	controller, err := NewRuntimeBatchController(runtime, registry, RuntimeBatchOptions{PrepareTimeout: time.Minute, CleanupTimeout: time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() { _, err := controller.PrepareAll(ctx, reservations, settings); done <- err }()
	<-runtime.started
	<-runtime.started
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatal("lost caller cancellation", err)
	}
	if len(registry.fenced) != 2 || len(registry.released) != 2 {
		t.Fatal("cancelled batch not cleaned")
	}
}

// Exercise the same status conversion as a cancelled lifecycle RPC.
type grpcPrepareRuntime struct{ *gatedPrepareRuntime }

func (r grpcPrepareRuntime) Prepare(ctx context.Context, reservation Reservation, settings runtimesettings.WorkerExecutionSettings) (contracts.WorkerHandle, error) {
	handle, err := r.gatedPrepareRuntime.Prepare(ctx, reservation, settings)
	if err == nil {
		return handle, nil
	}
	if errors.Is(err, context.Canceled) {
		err = status.FromContextError(err).Err()
	}
	attempt := newLifecycleAttempt(ctx, "prepare")
	return handle, attempt.invokeError(err)
}

func TestPrepareAllGRPCCancellationKeepsCause(t *testing.T) {
	for _, tc := range []struct {
		name    string
		failure int
		code    codes.Code
	}{{"first", 0, codes.Unavailable}, {"second", 1, codes.Unavailable}, {"remoteCancel", 1, codes.Canceled}, {"callerCancel", -1, codes.Canceled}} {
		t.Run(tc.name, func(t *testing.T) {
			reservations, settings := prepareFixture(t, 2)
			runtime := grpcPrepareRuntime{&gatedPrepareRuntime{started: make(chan string, 2), replies: map[string]chan error{"allocation_0": make(chan error, 1), "allocation_1": make(chan error, 1)}}}
			registry := &recordingAllocationRegistry{}
			controller, err := NewRuntimeBatchController(runtime, registry, RuntimeBatchOptions{PrepareTimeout: time.Minute, CleanupTimeout: time.Minute})
			if err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := make(chan error, 1)
			go func() { _, err := controller.PrepareAll(ctx, reservations, settings); done <- err }()
			<-runtime.started
			<-runtime.started
			if tc.failure < 0 {
				cancel()
			} else {
				id := reservations[tc.failure].Grant.AllocationID
				runtime.replies[id] <- status.Error(tc.code, "remote failure")
			}
			err = <-done
			if tc.failure < 0 {
				if !errors.Is(err, context.Canceled) {
					t.Fatalf("caller cancellation lost: %v", err)
				}
			} else {
				api, ok := errors.AsType[*RuntimeAPIError](err)
				if !ok || api.RPCStatus != tc.code || api.Retryable != (tc.code == codes.Unavailable) || errors.Is(err, context.Canceled) {
					t.Fatalf("expected only the initiating %s failure, got %v", tc.code, err)
				}
			}
			if len(registry.fenced) != 2 || len(registry.released) != 2 {
				t.Fatal("failed batch was not cleaned up")
			}
		})
	}
}
