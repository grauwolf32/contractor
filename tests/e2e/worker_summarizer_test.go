//go:build e2e

package e2e

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"

	"github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/localpki"
	"github.com/grauwolf32/contractor/internal/mtls"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimewire"
	"github.com/grauwolf32/contractor/internal/stageresult"
	"github.com/grauwolf32/contractor/internal/telemetry"
	"github.com/jackc/pgx/v5/pgxpool"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	"google.golang.org/protobuf/proto"
)

type summarizerProcessExpectation struct {
	workflow              string
	mode                  string
	state                 string
	summarized            bool
	normalCalls           int
	normalTokens          int64
	tokenUsageUnavailable int64
	summaryFailure        string
}

func TestWorkerSummarizerProductionBoundaries(t *testing.T) {
	if testing.Short() {
		t.Skip("end-to-end process test")
	}
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Fatal("CONTRACTOR_TEST_DATABASE_URL is required")
	}
	repositoryRoot := repoRoot(t)
	temporaryRoot := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 420*time.Second)
	defer cancel()

	isolateURL := isolatedDatabase(t, ctx, databaseURL)
	serverBinary := sharedServerBinary(t)
	runChecked(t, repositoryRoot, map[string]string{
		"CONTRACTOR_DATABASE_URL": isolateURL,
	}, serverBinary, "migrate")

	pkiRoot := filepath.Join(temporaryRoot, "pki")
	generator := localpki.Generator{}
	caPaths, err := generator.InitCA(pkiRoot, false)
	if err != nil {
		t.Fatalf("initialize test CA: %v", err)
	}
	leaf := localpki.LeafOptions{IPAddresses: []net.IP{net.ParseIP("127.0.0.1")}}
	controlPlanePaths, err := generator.IssueControlPlane(pkiRoot, localpki.ControlPlaneOptions{
		LeafOptions: leaf, URI: "urn:contractor:control-plane:worker-summarizer-e2e",
	})
	if err != nil {
		t.Fatalf("issue Control Plane certificate: %v", err)
	}
	agentPaths, err := generator.IssueAgent(pkiRoot, "worker-summarizer-e2e-agent", leaf)
	if err != nil {
		t.Fatalf("issue Runtime Agent certificate: %v", err)
	}

	gateway := newSummarizerGateway(llmGatewayToken)
	t.Cleanup(gateway.close)
	configRoot := stageE2EConfiguration(
		t, filepath.Join(repositoryRoot, "configs", "e2e"),
		filepath.Join(temporaryRoot, "configs"), gateway.URL(),
	)
	publicAddress := freeAddress(t)
	privateAddress := freeAddress(t)
	runtimeAddress := freeAddress(t)
	publicBaseURL := "http://" + publicAddress
	privateBaseURL := "https://" + privateAddress
	runtimeBaseURL := "https://" + runtimeAddress
	userID := "summarizer-e2e-user-" + randomHex(t, 8)
	localAuthFile := writeE2ELocalAuth(t, temporaryRoot, userID)
	server := startProcess(t, "Worker summarizer Go Server", repositoryRoot, map[string]string{
		"CONTRACTOR_DATABASE_URL":            isolateURL,
		"CONTRACTOR_OPERATOR_CONFIG_ROOT":    configRoot,
		"CONTRACTOR_PUBLIC_LISTEN":           publicAddress,
		"CONTRACTOR_PRIVATE_LISTEN":          privateAddress,
		"CONTRACTOR_PRIVATE_URL":             privateBaseURL,
		"CONTRACTOR_CA_FILE":                 caPaths.Certificate,
		"CONTRACTOR_CONTROL_PLANE_CERT_FILE": controlPlanePaths.Certificate,
		"CONTRACTOR_CONTROL_PLANE_KEY_FILE":  controlPlanePaths.PrivateKey,
		"CONTRACTOR_LLM_GATEWAY_TOKEN":       llmGatewayToken,
		"CONTRACTOR_PUBLIC_BEARER_TOKEN":     publicToken,
		"CONTRACTOR_LOCAL_AUTH_FILE":         localAuthFile,
		"CONTRACTOR_BROWSER_ORIGINS":         "https://ui.contractor.invalid",
	}, serverBinary, "serve")

	publicClient := &http.Client{Timeout: 5 * time.Second}
	waitForHTTP(t, ctx, server, publicClient, publicBaseURL+"/readyz", http.StatusOK)
	python := filepath.Join(repositoryRoot, "runtime", ".venv", "bin", "python")
	if info, statErr := os.Stat(python); statErr != nil || info.IsDir() {
		t.Fatalf("Python Runtime environment is missing at %s; run 'cd runtime && uv sync --locked'", python)
	}
	workRoot := filepath.Join(temporaryRoot, "runtime-work")
	runtimeProcess := startProcess(
		t, "Worker summarizer Python Runtime", filepath.Join(repositoryRoot, "runtime"),
		map[string]string{"PYTHONUNBUFFERED": "1"},
		python, "-m", "contractor_runtime", "--allocation-slots", "2",
		"--control-plane-url", privateBaseURL,
		"--advertised-control-url", runtimeBaseURL,
		"--advertised-a2a-url", runtimeBaseURL,
		"--ca-file", caPaths.Certificate,
		"--certificate-file", agentPaths.Certificate,
		"--private-key-file", agentPaths.PrivateKey,
		"--listen", runtimeAddress,
		"--work-root", workRoot,
		"--request-timeout-seconds", "10",
		"--shutdown-grace-seconds", "5",
	)
	controlClient := newMTLSClient(t, caPaths.Certificate, controlPlanePaths)
	waitForHTTP(t, ctx, runtimeProcess, controlClient, runtimeBaseURL+"/healthz", http.StatusOK)
	waitForProcessLog(t, ctx, runtimeProcess, "runtime agent registered")

	pool, err := pgxpool.New(ctx, isolateURL)
	if err != nil {
		t.Fatalf("open assertion database: %v", err)
	}
	t.Cleanup(pool.Close)
	input := uploadInput(t, publicClient, publicBaseURL)
	runIDs := make([]string, 0, 10)

	for _, expectation := range []summarizerProcessExpectation{
		{workflow: "worker-summarizer@1", mode: "cumulative", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000},
		{workflow: "worker-summarizer-context@1", mode: "context-window", state: "failed", summarized: true, normalCalls: 1, normalTokens: 7171},
		{workflow: "worker-summarizer@1", mode: "normal-final", state: "succeeded", normalCalls: 3, normalTokens: 20_010},
		// LiteLLM normalizes an omitted OpenAI usage member to zero-valued
		// metadata. Runtime recognizes that representation as unavailable and
		// never guesses it into either soft rule.
		{workflow: "worker-summarizer@1", mode: "missing-usage", state: "succeeded", normalCalls: 3, normalTokens: 20, tokenUsageUnavailable: 1},
		{workflow: "worker-summarizer-disabled@1", mode: "disabled", state: "succeeded", normalCalls: 3, normalTokens: 25_020},
		// Provider reasoning reaches the summary request only when the pinned
		// AgentTemplate enables it; a provider without reasoning still completes.
		{workflow: "worker-summarizer-reasoning@1", mode: "reasoning-on", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000},
		{workflow: "worker-summarizer@1", mode: "reasoning-off", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000},
		{workflow: "worker-summarizer-reasoning@1", mode: "reasoning-absent", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000},
	} {
		runID, allocationID := runSummarizerProcessScenario(
			t, ctx, server, runtimeProcess, gateway, publicClient, controlClient,
			pool, publicBaseURL, runtimeBaseURL, workRoot, input, expectation,
		)
		runIDs = append(runIDs, runID)
		waitForRuntimeReleased(
			t, ctx, runtimeProcess, controlClient, runtimeBaseURL, allocationID, workRoot,
		)
	}

	for _, expectation := range []summarizerProcessExpectation{
		{workflow: "worker-summarizer@1", mode: "invalid-summary", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000, summaryFailure: "result_invalid"},
		{workflow: "worker-summarizer@1", mode: "provider-timeout", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000, summaryFailure: "gateway_unavailable"},
		{workflow: "worker-summarizer@1", mode: "empty-summary", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000, summaryFailure: "gateway_unavailable"},
		{workflow: "worker-summarizer@1", mode: "thought-summary", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000, summaryFailure: "result_missing"},
		{workflow: "worker-summarizer@1", mode: "limited-summary", state: "failed", summarized: true, normalCalls: 1, normalTokens: 20_000, summaryFailure: "output_limit_exceeded"},
		{workflow: "worker-summarizer@1", mode: "reuse-after-failure", state: "succeeded", normalCalls: 3, normalTokens: 20_010},
	} {
		t.Run(expectation.mode, func(t *testing.T) {
			runID, allocationID := runSummarizerProcessScenario(
				t, ctx, server, runtimeProcess, gateway, publicClient, controlClient,
				pool, publicBaseURL, runtimeBaseURL, workRoot, input, expectation,
			)
			runIDs = append(runIDs, runID)
			waitForRuntimeReleased(
				t, ctx, runtimeProcess, controlClient, runtimeBaseURL, allocationID, workRoot,
			)
		})
	}

	cancelRunID := createWorkflowRunWithParameters(
		t, publicClient, publicBaseURL, "worker-summarizer@1",
		"worker-summarizer-cancel", input, map[string]string{"mode": "cancel-summary"},
	)
	runIDs = append(runIDs, cancelRunID)
	if err := gateway.WaitForSummary(ctx, "cancel-summary"); err != nil {
		t.Fatalf("wait for active terminal summarizer: %v", err)
	}
	cancelAllocationID := waitForActiveAllocationID(t, ctx, pool, cancelRunID)
	assertRequestedSummarizerState(
		t, ctx, controlClient, runtimeBaseURL, cancelAllocationID,
	)
	cancelWorkflowRun(t, publicClient, publicBaseURL, cancelRunID)
	cancelled := waitForRunState(
		t, ctx, server, runtimeProcess, gateway, publicClient, publicBaseURL,
		cancelRunID, "cancelled",
	)
	if len(cancelled.Attempts) != 1 || cancelled.Attempts[0].State != "cancelled" {
		t.Fatalf("cancelled summarizer attempt = %+v", cancelled.Attempts)
	}
	cancelReport := loadSummarizerProcessReport(t, ctx, pool, cancelRunID)
	assertSummarizerReport(t, cancelReport.Report.Worker, summarizerProcessExpectation{
		mode: "cancel-summary", summarized: true, normalCalls: 1,
		normalTokens: 20_000, summaryFailure: "cancelled",
	})
	if normal, summary := gateway.Counts("cancel-summary"); normal != 1 || summary != 1 {
		t.Fatalf("cancel-summary Gateway calls = %d/%d, want 1/1", normal, summary)
	}
	waitForRuntimeReleased(
		t, ctx, runtimeProcess, controlClient, runtimeBaseURL, cancelAllocationID, workRoot,
	)

	reuseRunID, reuseAllocationID := runSummarizerProcessScenario(
		t, ctx, server, runtimeProcess, gateway, publicClient, controlClient,
		pool, publicBaseURL, runtimeBaseURL, workRoot, input,
		summarizerProcessExpectation{
			workflow: "worker-summarizer@1", mode: "reuse-after-cancel",
			state: "succeeded", normalCalls: 3, normalTokens: 20_010,
		},
	)
	runIDs = append(runIDs, reuseRunID)
	waitForRuntimeReleased(
		t, ctx, runtimeProcess, controlClient, runtimeBaseURL, reuseAllocationID, workRoot,
	)

	continuedID := runSummaryContinuationProcess(t, ctx, server, runtimeProcess, gateway, publicClient, pool, publicBaseURL, input)
	runIDs = append(runIDs, continuedID)
	waitForRuntimeIdle(t, ctx, runtimeProcess, controlClient, runtimeBaseURL, workRoot)
	assertSummarizerGatewayCaptures(t, gateway)
	assertSummarizerRetentionSafe(t, ctx, pool, runIDs, server, runtimeProcess, gateway)
	if failures := gateway.Failures(); len(failures) != 0 {
		t.Fatalf("summarizer Gateway fixture failures: %v", failures)
	}
}

func runSummarizerProcessScenario(
	t *testing.T,
	ctx context.Context,
	server, runtimeProcess *childProcess,
	gateway *summarizerGateway,
	publicClient, controlClient *http.Client,
	pool *pgxpool.Pool,
	publicBaseURL, runtimeBaseURL, workRoot string,
	input artifactRef,
	expectation summarizerProcessExpectation,
) (string, string) {
	t.Helper()
	runID := createWorkflowRunWithParameters(
		t, publicClient, publicBaseURL, expectation.workflow,
		"worker-summarizer-"+expectation.mode, input,
		map[string]string{"mode": expectation.mode},
	)
	status := waitForRunState(
		t, ctx, server, runtimeProcess, gateway, publicClient, publicBaseURL,
		runID, expectation.state,
	)
	if expectation.mode == "reasoning-on" || expectation.mode == "reasoning-off" || expectation.mode == "reasoning-absent" {
		// Inspect the stored JSON directly: a decoder default must not hide a
		// writer that drops false from the immutable Run snapshot (TPL-R116).
		var includeReasoning []byte
		if err := pool.QueryRow(ctx, `
SELECT workflow_snapshot #> '{stages,summarize,agents,builder,template,summarizer,includeReasoning}'
FROM workflow_runs WHERE run_id = $1`, runID).Scan(&includeReasoning); err != nil {
			t.Fatalf("%s stored reasoning flag: %v", expectation.mode, err)
		}
		want := "true"
		if expectation.mode == "reasoning-off" {
			want = "false"
		}
		if string(includeReasoning) != want {
			t.Fatalf("%s stored includeReasoning = %q, want explicit %s", expectation.mode, includeReasoning, want)
		}
	}
	if len(status.Attempts) != 1 || status.Attempts[0].State != expectation.state {
		t.Fatalf("%s attempt = %+v", expectation.mode, status.Attempts)
	}
	attempt := status.Attempts[0]
	if attempt.Metrics == nil || !attempt.Metrics.ReportsComplete ||
		attempt.Metrics.ModelCalls != int64(expectation.normalCalls) ||
		attempt.Metrics.TotalTokens != expectation.normalTokens {
		t.Fatalf("%s public normal-loop metrics = %+v", expectation.mode, attempt.Metrics)
	}
	var stageResult stageresult.StageContentResult
	if err := json.Unmarshal(attempt.Result, &stageResult); err != nil {
		t.Fatalf("%s Stage result: %v (%s)", expectation.mode, err, attempt.Result)
	}
	if expectation.state == "succeeded" {
		if stageResult.Outcome != stageresult.StageSucceeded || stageResult.Error != nil {
			t.Fatalf("%s successful Stage result = %+v", expectation.mode, stageResult)
		}
		output, ok := status.Outputs["result"]
		selected := stageResult.Artifacts["result"]
		if !ok || output.Revision == nil || selected.Namespace != "builder" ||
			selected.Name != "result" || selected.Revision == nil {
			t.Fatalf("%s exact output/result = %+v / %+v", expectation.mode, status.Outputs, stageResult)
		}
		body, mediaType := download(
			t, publicClient, publicBaseURL+"/v1/runs/"+url.PathEscape(runID)+"/outputs/result",
		)
		want := "artifact produced for " + expectation.mode
		if string(body) != want || mediaType != "text/plain" {
			t.Fatalf("%s output = (%q, %q), want (%q, text/plain)", expectation.mode, body, mediaType, want)
		}
	} else if expectation.summaryFailure != "" {
		if stageResult.Outcome != stageresult.StageFailed || stageResult.Error == nil ||
			stageResult.Error.Code != "worker_summarization_failed" || !stageResult.Error.Retryable {
			t.Fatalf("%s failure Stage result = %+v", expectation.mode, stageResult)
		}
	} else if !stageResult.Summarized || stageResult.SummaryArtifact == nil || stageResult.Error == nil ||
		stageResult.Error.Code != stageresult.SummaryRequiredCode || stageResult.Error.Retryable {
		t.Fatalf("%s lost its summary without a continuation policy: %+v", expectation.mode, stageResult)
	}
	report := loadSummarizerProcessReport(t, ctx, pool, runID)
	assertSummarizerReport(t, report.Report.Worker, expectation)
	if expectation.mode == "cumulative" {
		metrics := report.Report.Worker.Metrics
		main, aux := metrics.PhaseModels["main"], metrics.PhaseModels["summarization"]
		if strings.TrimPrefix(main, "openai/") != "worker-model" || strings.TrimPrefix(aux, "openai/") != "worker-summarizer-model" {
			t.Fatalf("missing model selections: %v", metrics.PhaseModels)
		}
		var raw []byte
		if err := pool.QueryRow(ctx, `SELECT llm_cost FROM workflow_runs WHERE run_id=$1`, runID).Scan(&raw); err != nil {
			t.Fatal(err)
		}
		totals, err := reporting.DecodeLLMCostTotals(raw)
		if err != nil || totals.Usage == nil || totals.Usage.Groups["model:"+main].Total.Value != strconv.FormatInt(expectation.normalTokens, 10) || totals.Usage.Groups["model:"+aux].Total.Value != "18" {
			t.Fatalf("worker and summarizer token counts not retained independently: %+v %v", totals.Usage, err)
		}
	}
	if !report.Report.Runtime.Complete {
		t.Fatalf("%s Runtime report is incomplete: %+v", expectation.mode, report.Report.Runtime)
	}
	wantSummaryCalls := 0
	if expectation.summarized {
		wantSummaryCalls = 1
	}
	if normal, summary := gateway.Counts(expectation.mode); normal != expectation.normalCalls ||
		summary != wantSummaryCalls {
		t.Fatalf("%s Gateway calls = %d/%d, want %d/%d", expectation.mode,
			normal, summary, expectation.normalCalls, wantSummaryCalls)
	}
	return runID, report.AllocationID
}

func loadSummarizerProcessReport(
	t *testing.T,
	ctx context.Context,
	pool *pgxpool.Pool,
	runID string,
) telemetry.StoredAllocationReport {
	t.Helper()
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	executions, err := store.ListStageExecutions(ctx, runID)
	if err != nil || len(executions) != 1 {
		t.Fatalf("%s StageExecutions = (%+v, %v), want one", runID, executions, err)
	}
	reports, err := telemetry.NewRepository(pool).ListAllocationReports(ctx, executions[0].StageExecutionID)
	if err != nil || len(reports) != 1 {
		t.Fatalf("%s execution reports = (%+v, %v), want one", runID, reports, err)
	}
	return reports[0]
}

func assertSummarizerReport(
	t *testing.T,
	report reporting.ExecutionReport,
	expectation summarizerProcessExpectation,
) {
	t.Helper()
	metrics := report.Metrics
	if !report.Complete || metrics.ModelCalls == nil ||
		*metrics.ModelCalls != int64(expectation.normalCalls) ||
		metrics.TotalTokens == nil || *metrics.TotalTokens != expectation.normalTokens ||
		metrics.WorkerBudget == nil ||
		metrics.WorkerBudget.ObservedModelCalls != int64(expectation.normalCalls) ||
		metrics.WorkerBudget.ObservedToolCalls != 1 ||
		metrics.WorkerBudget.ObservedTotalTokens != expectation.normalTokens ||
		metrics.WorkerBudget.TokenUsageUnavailable != expectation.tokenUsageUnavailable {
		t.Fatalf("%s trusted Worker metrics = %+v; modelCalls=%v totalTokens=%v budget=%+v",
			expectation.mode, metrics, optionalInt64(metrics.ModelCalls),
			optionalInt64(metrics.TotalTokens), metrics.WorkerBudget)
	}
	tool := metrics.Tools["write_text_artifact"]
	if tool.Calls == nil || *tool.Calls != 1 || tool.Succeeded == nil || *tool.Succeeded != 1 {
		t.Fatalf("%s write_text_artifact metrics = %+v", expectation.mode, tool)
	}
	if !expectation.summarized {
		if metrics.Summarizer != nil {
			t.Fatalf("%s unexpectedly retained summarizer metrics: %+v", expectation.mode, metrics.Summarizer)
		}
		return
	}
	summary := metrics.Summarizer
	if summary == nil || summary.Attempts != 1 || summary.ModelCalls != 1 {
		t.Fatalf("%s summarizer metrics = %+v", expectation.mode, summary)
	}
	if expectation.summaryFailure == "" {
		if summary.Succeeded != 1 || summary.Failed != 0 || summary.TotalTokens != 18 ||
			summary.TokenUsageUnavailable != 0 || len(summary.FailureCodes) != 0 {
			t.Fatalf("%s successful summarizer metrics = %+v", expectation.mode, summary)
		}
		return
	}
	if summary.Succeeded != 0 || summary.Failed != 1 ||
		summary.FailureCodes[expectation.summaryFailure] != 1 {
		t.Fatalf("%s failed summarizer metrics = %+v", expectation.mode, summary)
	}
	if expectation.mode == "provider-timeout" &&
		(summary.TotalTokens != 0 || summary.TokenUsageUnavailable != 1) {
		t.Fatalf("%s provider failure usage = %+v", expectation.mode, summary)
	}
	if (expectation.mode == "empty-summary" || expectation.mode == "thought-summary" || expectation.mode == "limited-summary") &&
		(summary.TotalTokens != 18 || summary.TokenUsageUnavailable != 0) {
		t.Fatalf("%s rejected/empty summary lost known usage: %+v", expectation.mode, summary)
	}
}

func optionalInt64(value *int64) any {
	if value == nil {
		return nil
	}
	return *value
}

func waitForActiveAllocationID(
	t *testing.T,
	ctx context.Context,
	pool *pgxpool.Pool,
	runID string,
) string {
	t.Helper()
	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()
	for {
		var allocationID string
		err := pool.QueryRow(ctx, `
SELECT allocation.allocation_id
FROM stage_allocations AS allocation
JOIN stage_executions AS execution
  ON execution.stage_execution_id = allocation.stage_execution_id
WHERE execution.run_id = $1
ORDER BY allocation.created_at DESC
LIMIT 1`, runID).Scan(&allocationID)
		if err == nil && allocationID != "" {
			return allocationID
		}
		select {
		case <-ctx.Done():
			t.Fatalf("wait for active allocation: %v", ctx.Err())
		case <-ticker.C:
		}
	}
}

func assertRequestedSummarizerState(
	t *testing.T,
	ctx context.Context,
	client *http.Client,
	runtimeBaseURL, allocationID string,
) {
	t.Helper()
	authority, err := mtls.GRPCAuthority(runtimeBaseURL)
	if err != nil {
		t.Fatal(err)
	}
	transport := client.Transport.(*http.Transport)
	channel, err := grpc.NewClient(authority, grpc.WithTransportCredentials(credentials.NewTLS(transport.TLSClientConfig)), grpc.WithDisableRetry())
	if err != nil {
		t.Fatal(err)
	}
	defer channel.Close()
	response, err := runtimepb.NewRuntimeLifecycleClient(channel).ReadState(ctx, &runtimepb.StateReadRequest{AllocationId: proto.String(allocationID)}, grpc.MaxCallRecvMsgSize(runtimewire.MaxStateMessageBytes))
	if err != nil {
		t.Fatalf("read active summarizer State: %v", err)
	}
	result, err := runtimewire.WorkerStateResult(response, 0)
	if err != nil {
		t.Fatalf("decode active summarizer State: %v", err)
	}
	snapshot := result.Snapshot
	body := string(response.GetSnapshot().GetJson())

	if snapshot.State.CurrentInvocation == nil ||
		snapshot.State.CurrentInvocation.Summarizer.Phase != "requested" ||
		snapshot.State.CurrentInvocation.Summarizer.RequestStateRevision == nil ||
		snapshot.State.CurrentInvocation.Summarizer.ModelCalls != 0 {
		t.Fatalf("active summarizer State = %+v", snapshot.State.CurrentInvocation)
	}
	for _, forbidden := range []string{llmGatewayToken, summarizerTranscriptCanary, summarizerReasoningCanary} {
		if strings.Contains(body, forbidden) {
			t.Fatalf("active Worker State retained forbidden summarizer data")
		}
	}
}

func cancelWorkflowRun(t *testing.T, client *http.Client, baseURL, runID string) {
	t.Helper()
	request, err := http.NewRequest(
		http.MethodPost, baseURL+"/v1/runs/"+url.PathEscape(runID)+"/cancel",
		strings.NewReader(`{"reason":"summarizer cancellation boundary"}`),
	)
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Authorization", "Bearer "+publicToken)
	request.Header.Set("Content-Type", "application/json")
	response := do(t, client, request, http.StatusAccepted)
	response.Body.Close()
}

func assertSummarizerGatewayCaptures(t *testing.T, gateway *summarizerGateway) {
	t.Helper()
	captures := gateway.Captures()
	summaryCount, reasoningCount := 0, 0
	for _, capture := range captures {
		if capture.Model != "worker-summarizer-model" {
			continue
		}
		summaryCount++
		if capture.ReasoningTagged {
			reasoningCount++
			if capture.Mode != "reasoning-on" {
				t.Fatalf("%s summarizer received reasoning it did not enable", capture.Mode)
			}
		}
		if len(capture.Tools) != 0 || !capture.ResponseSchema ||
			capture.MaxOutputTokens != 2048 || !capture.TranscriptPresent ||
			!capture.SecretRedacted {
			t.Fatalf("unsafe or unpinned summarizer capture: %+v", capture)
		}
	}
	if summaryCount != 12 || reasoningCount != 1 {
		t.Fatalf("terminal summarizer requests = %d with reasoning %d, want 12 and 1",
			summaryCount, reasoningCount)
	}
	encoded, err := json.Marshal(captures)
	if err != nil {
		t.Fatal(err)
	}
	for _, forbidden := range []string{llmGatewayToken, summarizerTranscriptCanary, summarizerReasoningCanary} {
		if bytes.Contains(encoded, []byte(forbidden)) {
			t.Fatalf("Gateway retained forbidden request material")
		}
	}
}

func runSummaryContinuationProcess(t *testing.T, ctx context.Context, server, runtimeProcess *childProcess,
	gateway *summarizerGateway, client *http.Client, pool *pgxpool.Pool, baseURL string, input artifactRef) string {
	t.Helper()
	runID := createWorkflowRunWithParameters(t, client, baseURL, "worker-summary-continuation@1", "worker-summary-continuation", input, map[string]string{"mode": "continuation"})
	status := waitForRunState(t, ctx, server, runtimeProcess, gateway, client, baseURL, runID, "succeeded")
	if len(status.Attempts) != 2 || status.Attempts[0].State != "failed" || status.Attempts[1].State != "succeeded" {
		t.Fatalf("summary attempts: %+v", status.Attempts)
	}
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	executions, err := store.ListStageExecutions(ctx, runID)
	if err != nil || len(executions) != 2 {
		t.Fatalf("continuation executions: %v", err)
	}
	source, target := executions[0], executions[1]
	if source.AcceptedResult == nil || !source.AcceptedResult.Summarized || source.AcceptedResult.SummaryArtifact == nil ||
		source.AcceptedResult.Artifacts["result"].Revision != nil || source.AcceptedResult.Artifacts["progress"].Revision == nil ||
		target.ExecutionConfigVariant != runstore.StageExecutionConfigSummaryEscalation || target.StageContext.Continuation == nil ||
		!reflect.DeepEqual(source.StageContext.Artifacts, target.StageContext.Artifacts) {
		t.Fatal("partial result was lost, treated as final, or changed context")
	}
	var originalStage, continuedStage resolved.ResolvedStage
	if err := json.Unmarshal(source.StageSpecSnapshot, &originalStage); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(target.StageSpecSnapshot, &continuedStage); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(originalStage.Agents, continuedStage.Agents) || !reflect.DeepEqual(originalStage.Result, continuedStage.Result) ||
		originalStage.Objective != continuedStage.Objective || originalStage.Instructions != continuedStage.Instructions {
		t.Fatal("continuation changed original authority or Worker binding")
	}
	if originalStage.PlannerContextManagement != nil || continuedStage.PlannerContextManagement == nil ||
		continuedStage.PlannerContextManagement.Strategy != resolved.PlannerContextCompact ||
		continuedStage.ExecutionConfig.Planner.CompactorModelPolicy == nil ||
		continuedStage.ExecutionConfig.Planner.CompactorModelPolicy.Ref.PolicyID != "compactor" {
		t.Fatal("continuation did not preserve its Planner compaction budget policy")
	}
	compactor := continuedStage.ExecutionConfig.Planner.CompactorModelPolicy
	planner := continuedStage.ExecutionConfig.Planner.ModelPolicy
	if compactor.ModelSource == nil || compactor.ModelSource.Ref != planner.Ref ||
		compactor.InferencePolicy().ContextWindowTokens != planner.ContextWindowTokens {
		t.Fatal("continuation compactor did not inherit its Planner model and context")
	}
	gateway.mu.Lock()
	compactions := gateway.compactorCalls
	gateway.mu.Unlock()
	if compactions != 1 {
		t.Fatalf("continuation Planner compactions = %d, want one", compactions)
	}
	summary := source.AcceptedResult.SummaryArtifact
	raw, _ := download(t, client, baseURL+"/v1/runs/"+runID+"/artifacts/"+summary.Namespace+"/"+summary.Name+"?revision="+url.QueryEscape(*summary.Revision))
	if string(raw) != "Terminal summary for continuation" {
		t.Fatalf("summary bytes: %q", raw)
	}
	body, _ := download(t, client, baseURL+"/v1/runs/"+runID+"/outputs/result")
	if string(body) != "artifact produced for continuation" {
		t.Fatalf("continued output: %q", body)
	}
	normal, summaries := gateway.Counts("continuation")
	if normal != 4 || summaries != 1 {
		t.Fatalf("continuation repeated source work: normal=%d summary=%d", normal, summaries)
	}
	reports := telemetry.NewRepository(pool)
	allocations := make([]runstore.StageAllocation, 0, 2)
	for _, e := range executions {
		want := 1
		if e.StageExecutionID == target.StageExecutionID {
			want = 2
		}
		rows, err := store.ListStageAllocations(ctx, e.StageExecutionID)
		if err != nil || len(rows) != want {
			t.Fatalf("continuation allocations: %v", err)
		}
		stored, err := reports.ListAllocationReports(ctx, e.StageExecutionID)
		if err != nil || len(stored) != want {
			t.Fatalf("cumulative reports: %v", err)
		}
		for _, report := range stored {
			if !report.Report.Worker.Complete || !report.Report.Runtime.Complete {
				t.Fatal("incomplete continuation allocation report")
			}
		}
		for _, allocation := range rows {
			if !allocation.WorkerRuntimeRef.IsPlanner() {
				allocations = append(allocations, allocation)
			}
		}
	}
	if allocations[0].Namespace != allocations[1].Namespace || allocations[0].AgentTemplateRef != allocations[1].AgentTemplateRef ||
		allocations[0].LogicalAgentName != allocations[1].LogicalAgentName || allocations[0].AllocationID == allocations[1].AllocationID {
		t.Fatal("continuation changed the logical Worker or reused its old allocation")
	}
	if status.Attempts[0].Metrics == nil || status.Attempts[1].Metrics == nil ||
		status.Attempts[0].Metrics.TotalTokens != 20000 || status.Attempts[1].Metrics.TotalTokens != 2*3075+10+60+30 {
		t.Fatal("previous usage disappeared from public attempts")
	}
	return runID
}

func assertSummarizerRetentionSafe(
	t *testing.T,
	ctx context.Context,
	pool *pgxpool.Pool,
	runIDs []string,
	server, runtimeProcess *childProcess,
	gateway *summarizerGateway,
) {
	t.Helper()
	queries := []string{
		`SELECT COALESCE(runtime_config_snapshot::text || state_reason_code || state_reason_message, '') FROM workflow_runs WHERE run_id = $1`,
		`SELECT COALESCE(string_agg(data::text, E'\n'), '') FROM workflow_run_events WHERE run_id = $1`,
		`SELECT COALESCE(string_agg(session.state::text, E'\n'), '') FROM planner_sessions AS session JOIN stage_executions AS execution ON execution.stage_execution_id = session.stage_execution_id WHERE execution.run_id = $1`,
		`SELECT COALESCE(string_agg(report.report::text, E'\n'), '') FROM planner_execution_reports AS report JOIN stage_executions AS execution ON execution.stage_execution_id = report.stage_execution_id WHERE execution.run_id = $1`,
		`SELECT COALESCE(string_agg(report.report::text, E'\n'), '') FROM allocation_execution_reports AS report JOIN stage_executions AS execution ON execution.stage_execution_id = report.stage_execution_id WHERE execution.run_id = $1`,
		`SELECT COALESCE(string_agg(metrics.metrics::text || metrics.summary::text, E'\n'), '') FROM stage_metrics AS metrics JOIN stage_executions AS execution ON execution.stage_execution_id = metrics.stage_execution_id WHERE execution.run_id = $1`,
	}
	for _, runID := range runIDs {
		for _, query := range queries {
			var retained string
			if err := pool.QueryRow(ctx, query, runID).Scan(&retained); err != nil {
				t.Fatalf("read retained summarizer surface for %s: %v", runID, err)
			}
			for _, forbidden := range []string{
				publicToken, llmGatewayToken, summarizerTranscriptCanary, summarizerReasoningCanary,
				"Contractor terminal Worker summary input",
			} {
				if strings.Contains(retained, forbidden) {
					t.Fatalf("retained summarizer surface for %s exposed forbidden data", runID)
				}
			}
		}
	}
	for _, process := range []*childProcess{server, runtimeProcess} {
		logs := process.logs.redacted()
		for _, forbidden := range []string{publicToken, llmGatewayToken, summarizerTranscriptCanary, summarizerReasoningCanary} {
			if strings.Contains(logs, forbidden) {
				t.Fatalf("%s logs exposed summarizer credential/transcript data", process.name)
			}
		}
	}
	if failures := gateway.Failures(); len(failures) != 0 {
		t.Fatalf("Gateway fixture recorded failures before retention check: %v", failures)
	}
}
