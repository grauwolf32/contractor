package scan

import (
	"time"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/planner"
)

func (p *execution) ExecutionReport() (reporting.ExecutionReport, bool) {
	p.reportMu.RLock()
	defer p.reportMu.RUnlock()
	return p.report, p.hasReport
}

// Only work observed in this invocation is counted. Recovered jobs belong to
// their original execution, and delegated Worker usage has its own report.
// Aggregates occupy constant space even for a maximum-sized scan plan; the
// ordinary scan report already owns per-job outcomes and coverage.
func (p *execution) finishReport(started time.Time, calls, failed int64, runErr error) {
	zero := int64(0)
	duration, succeeded := max(0, time.Since(started).Milliseconds()), calls-failed
	report := reporting.ExecutionReport{
		ReportID: "planner-scan-" + p.invocation.StageExecutionID,
		Complete: true,
		Metrics: reporting.ExecutionMetrics{
			LLMCost:      &reporting.LLMCost{Currency: "USD", Groups: []reporting.LLMCostGroup{}},
			DurationMS:   &duration,
			ModelCalls:   &zero,
			InputTokens:  &zero,
			OutputTokens: &zero,
			TotalTokens:  &zero,
			Tools: map[string]reporting.ToolMetrics{
				"a2a.invoke": {Calls: &calls, Succeeded: &succeeded, Failed: &failed},
			},
		},
		ToolCalls: []reporting.ToolCallRecord{},
		Errors:    []reporting.ExecutionError{},
	}
	if runErr != nil {
		failure := planner.FailureFrom(runErr)
		report.Errors = append(report.Errors, reporting.ExecutionError{
			Code: failure.Code, Message: failure.Message, Retryable: &failure.Retryable,
		})
	}
	p.reportMu.Lock()
	p.report, p.hasReport = report, true
	p.reportMu.Unlock()
}
