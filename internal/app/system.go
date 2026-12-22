package app

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"time"

	"github.com/grauwolf32/contractor/internal/mtls"
	"github.com/grauwolf32/contractor/internal/runtimewire"
	"golang.org/x/net/http2"
)

type backgroundRunner interface {
	Run(context.Context) error
}

type backgroundRunnerGroup []backgroundRunner

func (g backgroundRunnerGroup) Run(ctx context.Context) error {
	if len(g) == 0 {
		return errors.New("background runner group is empty")
	}
	groupContext, cancel := context.WithCancel(ctx)
	defer cancel()
	results := make(chan error, len(g))
	for _, runner := range g {
		go func(current backgroundRunner) { results <- current.Run(groupContext) }(runner)
	}
	first := <-results
	cancel()
	result := first
	for remaining := 1; remaining < len(g); remaining++ {
		result = errors.Join(result, <-results)
	}
	return result
}

// ServeSystem keeps the private mTLS API available while the public listener
// stops and the Scheduler drains. This lets in-flight allocation cleanup finish
// before Runtime Agent control and Artifact routes disappear.
func ServeSystem(
	ctx, ownership context.Context,
	publicListener net.Listener,
	privateListener net.Listener,
	shutdownTimeout time.Duration,
	logger *slog.Logger,
	publicHandler http.Handler,
	privateHandler http.Handler,
	runner backgroundRunner,
) error {
	if publicListener == nil || privateListener == nil || publicHandler == nil ||
		privateHandler == nil || runner == nil {
		return fmt.Errorf("Server system dependencies are incomplete")
	}
	if shutdownTimeout <= 0 {
		return fmt.Errorf("shutdown timeout must be positive")
	}
	baseContext := func(net.Listener) context.Context { return context.WithoutCancel(ctx) }
	publicServer := &http.Server{
		Handler: publicHandler, ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout: time.Minute, BaseContext: baseContext,
	}
	// Runtime Agents reuse private connections; an idle one closes after
	// the private listener idle bound, longer than their idle reuse (CTL-R165).
	privateServer := &http.Server{
		Handler: privateHandler, ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout: mtls.PrivateListenerIdleTimeout, BaseContext: baseContext,
		MaxHeaderBytes: runtimewire.MaxMetadataBytes,
	}
	if err := http2.ConfigureServer(privateServer, &http2.Server{MaxConcurrentStreams: runtimewire.MaxConcurrentRPCs, MaxUploadBufferPerStream: runtimewire.BulkWindowBytes, MaxUploadBufferPerConnection: runtimewire.BulkWindowBytes}); err != nil {
		return fmt.Errorf("configure private HTTP/2 listener: %w", err)
	}

	schedulerContext, cancelScheduler := context.WithCancel(context.WithoutCancel(ctx))
	defer cancelScheduler()

	// Lease loss must interrupt a graceful drain even if an HTTP listener
	// reported its exit first. Close servers, not only their listen sockets:
	// the former also retire already accepted connections.
	leaseLossDone := make(chan struct{})
	stopLeaseLoss := context.AfterFunc(ownership, func() {
		defer close(leaseLossDone)
		if errors.Is(context.Cause(ownership), errControlPlaneLeaseLost) {
			cancelScheduler()
			_ = publicServer.Close()
			_ = privateServer.Close()
		}
	})
	defer func() {
		if !stopLeaseLoss() {
			<-leaseLossDone
		}
	}()

	publicDone := make(chan error, 1)
	privateDone := make(chan error, 1)
	schedulerDone := make(chan error, 1)
	go func() { publicDone <- normalizeServeError(publicServer.Serve(publicListener)) }()
	go func() { privateDone <- normalizeServeError(privateServer.Serve(privateListener)) }()
	go func() { schedulerDone <- runner.Run(schedulerContext) }()

	logger.Info(
		"contractor server listening",
		"public_address", publicListener.Addr().String(),
	)

	var firstErr error
	publicFinished, privateFinished, schedulerFinished := false, false, false
	select {
	case <-ctx.Done():
	case err := <-publicDone:
		publicFinished = true
		firstErr = componentError("public HTTP server", err)
	case err := <-privateDone:
		privateFinished = true
		firstErr = componentError("private HTTP server", err)
	case err := <-schedulerDone:
		schedulerFinished = true
		firstErr = componentError("Workflow Scheduler", err)
	}

	publicShutdownContext, cancelPublicShutdown := context.WithTimeout(context.Background(), shutdownTimeout)
	if err := publicServer.Shutdown(publicShutdownContext); err != nil {
		_ = publicServer.Close()
		firstErr = errors.Join(firstErr, fmt.Errorf("shutdown public HTTP server: %w", err))
	}
	if !publicFinished {
		select {
		case err := <-publicDone:
			firstErr = errors.Join(firstErr, componentError("public HTTP server", err))
		case <-publicShutdownContext.Done():
			firstErr = errors.Join(firstErr, fmt.Errorf("public HTTP server did not stop: %w", publicShutdownContext.Err()))
		}
	}
	cancelPublicShutdown()

	cancelScheduler()
	schedulerShutdownContext, cancelSchedulerShutdown := context.WithTimeout(context.Background(), shutdownTimeout)
	if !schedulerFinished {
		select {
		case err := <-schedulerDone:
			firstErr = errors.Join(firstErr, componentError("Workflow Scheduler", err))
		case <-schedulerShutdownContext.Done():
			firstErr = errors.Join(firstErr, fmt.Errorf("Workflow Scheduler exceeded shutdown timeout: %w", schedulerShutdownContext.Err()))
			// The Scheduler owns the database pool and blob store while its lanes
			// drain. The caller must not close those resources before Run returns.
			firstErr = errors.Join(firstErr, componentError("Workflow Scheduler", <-schedulerDone))
		}
	}
	cancelSchedulerShutdown()

	privateShutdownContext, cancelPrivateShutdown := context.WithTimeout(context.Background(), shutdownTimeout)
	if err := privateServer.Shutdown(privateShutdownContext); err != nil {
		_ = privateServer.Close()
		firstErr = errors.Join(firstErr, fmt.Errorf("shutdown private HTTP server: %w", err))
	}
	if !privateFinished {
		select {
		case err := <-privateDone:
			firstErr = errors.Join(firstErr, componentError("private HTTP server", err))
		case <-privateShutdownContext.Done():
			firstErr = errors.Join(firstErr, fmt.Errorf("private HTTP server did not stop: %w", privateShutdownContext.Err()))
		}
	}
	cancelPrivateShutdown()
	logger.Info("contractor server stopped")
	return firstErr
}

func normalizeServeError(err error) error {
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

func componentError(component string, err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("%s: %w", component, err)
}
