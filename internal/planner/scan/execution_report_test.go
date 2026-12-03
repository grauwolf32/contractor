package scan

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/planner"
)

func TestExecutionReportObservedAfterEveryScanExit(t *testing.T) {
	for _, mode := range []string{"success", "transport-failure", "worker-failure", "cancelled", "recovered", "claim-failure"} {
		t.Run(mode, func(t *testing.T) {
			h := newFactoryHarness(t, 3)
			ctx := t.Context()
			wantCalls, wantFailed := int64(3), int64(0)
			switch mode {
			case "transport-failure":
				h.invoker.invokeErr = errors.New("private transport content")
				wantCalls, wantFailed = 1, 1
			case "worker-failure":
				h.invoker.failureCode = "scan_failed"
				wantFailed = 3
			case "cancelled":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
				wantCalls = 0
			case "recovered":
				h.run(t)
				wantCalls = 0
			case "claim-failure":
				h.sessions.rejectClaim = true
				h.sessions.claimErr = errors.New("private store content")
				wantCalls = 0
			}
			instance := h.instance(t)
			provider, ok := instance.(planner.ReportProvider)
			if !ok {
				t.Fatal("Scan Planner does not provide an execution report")
			}
			if _, ready := provider.ExecutionReport(); ready {
				t.Fatal("report advertised before Run returned")
			}
			_, _ = instance.Run(ctx)
			report, ready := provider.ExecutionReport()
			if !ready || !report.Complete || report.Validate() != nil {
				t.Fatalf("invalid final report: %+v", report)
			}
			if report.Metrics.ModelCalls == nil || *report.Metrics.ModelCalls != 0 ||
				report.Metrics.TotalTokens == nil || *report.Metrics.TotalTokens != 0 || report.Metrics.LLMCost == nil || report.Metrics.LLMCost.Calls != 0 {
				t.Fatalf("model-free observations missing: %+v", report.Metrics)
			}
			invoked := report.Metrics.Tools["a2a.invoke"]
			if invoked.Calls == nil || *invoked.Calls != wantCalls || invoked.Failed == nil || *invoked.Failed != wantFailed {
				t.Fatalf("actual dispatch counts=%+v want calls=%d failed=%d", invoked, wantCalls, wantFailed)
			}
			if mode == "claim-failure" && (len(report.Errors) != 1 || strings.Contains(report.Errors[0].Message, "private store content")) {
				t.Fatalf("unsafe or missing Planner failure: %+v", report.Errors)
			}
		})
	}
}
