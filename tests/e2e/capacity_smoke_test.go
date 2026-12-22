//go:build e2e

package e2e

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/tests/internal/capacitysmoke"
	"github.com/jackc/pgx/v5/pgxpool"
)

// This driver never accepts a Workflow, URL, load level or model as input.
func TestCapacitySmokeProcess(t *testing.T) {
	if testing.Short() {
		t.Fatal("capacity smoke needs Server and Runtime processes")
	}
	if os.Getenv("CONTRACTOR_CAPACITY_REPORT_DIR") == "" {
		t.Fatal("CONTRACTOR_CAPACITY_REPORT_DIR is required")
	}
	if !t.Run("create-response", checkCapacityCreateResponses) {
		return
	}
	runSchedulerConcurrency(t, capacitySmoke)
}

type poolSpec struct {
	isolateURL, repositoryRoot, configRoot string
	server                                 *childProcess
	runtimes                               []*childProcess
	gateway                                *schedulerConcurrencyGateway
	client                                 *http.Client
	baseURL                                string
	uploaded                               artifactRef
	settings                               schedulerSettingsPayload
	etag                                   string
}

func requireLocalCapacityDatabase(t *testing.T, dataSource string) {
	t.Helper()
	u, err := url.Parse(dataSource)
	if err != nil || u == nil || (u.Scheme != "postgresql" && u.Scheme != "postgres") {
		t.Fatal("capacity smoke requires a loopback PostgreSQL URL")
	}
	// CI's disposable database uses plaintext on loopback. Do not accept
	// query options that could choose a different endpoint.
	if u.RawQuery != "" && u.RawQuery != "sslmode=disable" {
		t.Fatal("capacity smoke accepts only sslmode=disable as a database URL option")
	}
	if ip := net.ParseIP(u.Hostname()); ip == nil || !ip.IsLoopback() {
		t.Fatal("capacity smoke database must use a numeric loopback address")
	}
}

func stageSmokeCatalog(t *testing.T, repositoryRoot, root string) {
	t.Helper()
	copyManifest, err := os.ReadFile(filepath.Join(repositoryRoot, "configs", "workflows", "artifact_copy.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "workflows", "artifact_copy.yaml"), copyManifest, 0600); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "workflows", "streamline_copy.yaml")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	raw = bytes.ReplaceAll(raw, []byte("modelPolicy: planner@1"), []byte("modelPolicy: planner_fixture_a@1"))
	raw = bytes.ReplaceAll(raw, []byte("modelPolicy: worker@1"), []byte("modelPolicy: worker_fixture_a@1"))
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
}

func observeCapacitySmoke(t *testing.T, ctx context.Context, h poolSpec) {
	t.Helper()
	pool, err := pgxpool.New(ctx, h.isolateURL)
	if err != nil {
		t.Fatal("open disposable capacity assertion database")
	}
	defer pool.Close()
	if err := pool.Ping(ctx); err != nil {
		t.Fatal("capacity assertion database is unavailable")
	}
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	settings := replaceSchedulerSettings(t, h.client, h.baseURL, h.etag, map[string]int{"fixture-a": 2, "fixture-b": 1})
	if settings.ModelLimits["fixture-a"] != 2 || settings.ToolMaximum != 2 {
		t.Fatal("fixture capacity settings were not accepted")
	}
	cmd := exec.CommandContext(ctx, "git", "rev-parse", "HEAD")
	cmd.Dir = h.repositoryRoot
	raw, err := cmd.Output()
	if err != nil {
		t.Fatal("cannot read repository revision for capacity report")
	}
	revision := strings.TrimSpace(string(raw))
	digest := capacityFixtureDigest(t, h.configRoot, []byte(e2eInput))

	var reports []capacitysmoke.Report
	for _, scenario := range []struct {
		name, workflow string
		slots          int
		parameters     map[string]string
	}{
		{"passthrough", "artifact-report-fixture@1", 1, nil},
		{"streamline", "streamline-copy@1", 2, map[string]string{"mode": "streamline-strict"}},
		{"server-copy", "artifact-copy@1", 0, nil},
	} {
		ok := t.Run(scenario.name, func(t *testing.T) {
			report := capacitysmoke.Report{
				Scenario: scenario.name, Revision: revision, FixtureDigest: digest,
				Machine: runtime.GOOS + "/" + runtime.GOARCH, Backend: "postgres", Seed: 0, DatabaseAvailable: true,
				Limits: capacitysmoke.Limits{PoolSize: int(pool.Config().MaxConns), Lanes: 2, Slots: 4, SlotsPerStage: scenario.slots, ExpectedRuns: 10,
					Labels: []string{}, ProfileIDs: []string{}, ProfileLimits: map[string]int{}},
				Peaks: capacitysmoke.Peaks{ProfilePlaces: map[string]int{}},
			}
			if scenario.slots > 0 {
				report.Limits.ProfileIDs = []string{"fixture-a"}
				report.Limits.ProfileLimits["fixture-a"] = 2
			}
			ids := make([]string, 0, report.Limits.ExpectedRuns)
			seen := map[string]bool{}
			defer func() {
				if !t.Failed() {
					return
				}
				h.gateway.releaseBarrier()
				cleanup, cancel := context.WithTimeout(context.Background(), 3*time.Second)
				defer cancel()
				stopCapacityRuns(cleanup, h, ids)
			}()
			for i := 0; i < report.Limits.ExpectedRuns; i++ {
				key := fmt.Sprintf("capacity-%s-%02d", scenario.name, i+1)
				submitted := time.Now().UTC()
				id := createCapacityRun(t, ctx, h, scenario.workflow, key, scenario.parameters, i == 0, &ids)
				if seen[id] {
					t.Fatalf("duplicate accepted Run ID %s", id)
				}
				seen[id] = true
				accepted := time.Now().UTC()
				report.Runs = append(report.Runs, capacitysmoke.Run{Key: key, ID: id, Submitted: &submitted, Accepted: &accepted})
			}
			if scenario.slots > 0 {
				waitForGatewayInitialCalls(t, ctx, h.server, h.runtimes, h.gateway, 2)
				initial, held, maximum := h.gateway.snapshot()
				if initial != 2 || held != 2 || maximum != 2 {
					t.Fatalf("held fixture calls: initial=%d held=%d peak=%d; want 2 each", initial, held, maximum)
				}
				byInstance := map[string]int{}
				report.Peaks.Lanes, report.Peaks.Slots = capacityHeldCounts(t, ctx, store, ids, scenario.slots, byInstance)
				if report.Peaks.Lanes != 2 {
					t.Fatalf("admitted lanes=%d, want 2", report.Peaks.Lanes)
				}
				report.Peaks.ProfilePlaces["fixture-a"] = report.Peaks.Lanes
				for _, count := range byInstance {
					if count > 2 {
						t.Fatal("observed Runtime slot ceiling exceeded")
					}
				}
				h.gateway.releaseBarrier()
			}
			waitForSchedulerRuns(t, ctx, h.server, h.runtimes, h.gateway, h.client, h.baseURL, ids)
			waitForCapacityRelease(t, ctx, store, report.Runs, scenario.slots)
			if scenario.slots > 0 {
				if err := h.gateway.resetBarrier(); err != nil {
					t.Fatal(err)
				}
			} else if initial, _, _ := h.gateway.snapshot(); initial != 0 {
				t.Fatal("zero-slot Server fixture used the local model gateway")
			}
			report.Cleanup = capacitysmoke.Cleanup{Observed: true}
			if scenario.slots == 0 {
				for _, id := range ids {
					actual, _ := download(t, h.client, h.baseURL+"/v1/runs/"+url.PathEscape(id)+"/outputs/result")
					if !bytes.Equal(actual, []byte(e2eInput)) {
						t.Fatal("Server copy changed fixture bytes")
					}
				}
			}
			if err := capacitysmoke.Validate(report); err != nil {
				t.Fatalf("capacity report: %v", err)
			}
			reports = append(reports, report)
		})
		if !ok {
			t.FailNow()
		}
	}
	verifyMixedCapacityBlock(t, ctx, pool, store, h)
	dir := os.Getenv("CONTRACTOR_CAPACITY_REPORT_DIR")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	for _, report := range reports {
		var output bytes.Buffer
		if err := capacitysmoke.Write(&output, report); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, report.Scenario+".json"), output.Bytes(), 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func capacityFixtureDigest(t *testing.T, root string, payload []byte) string {
	t.Helper()
	hash := sha256.New()
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		name, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		// Local listener ports are incidental and must not change the digest.
		if strings.HasPrefix(filepath.ToSlash(name), "llm-gateways/") {
			for i, line := range bytes.Split(data, []byte("\n")) {
				if bytes.Contains(line, []byte("http://127.0.0.1:")) {
					lines := bytes.Split(data, []byte("\n"))
					lines[i] = []byte("loopback-fixture")
					data = bytes.Join(lines, []byte("\n"))
				}
			}
		}
		fmt.Fprintf(hash, "%s\x00%d\x00", filepath.ToSlash(name), len(data))
		_, _ = hash.Write(data)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(hash, "input\x00%d\x00", len(payload))
	_, _ = hash.Write(payload)
	return fmt.Sprintf("sha256:%x", hash.Sum(nil))
}

func createCapacityRun(t *testing.T, ctx context.Context, h poolSpec, workflow, key string, parameters map[string]string, simulateLostReply bool, ids *[]string) string {
	t.Helper()
	if parameters == nil {
		parameters = map[string]string{}
	}
	body, err := json.Marshal(map[string]any{"workflow": workflow, "parameters": parameters, "artifacts": map[string]artifactRef{"source": h.uploaded}})
	if err != nil {
		t.Fatal(err)
	}
	id, err := submitCapacityRun(ctx, h, key, body, simulateLostReply)
	if err != nil {
		t.Fatalf("fixture create %s: %v", key, err)
	}
	*ids = append(*ids, id)
	return id
}

// Reuse the exact body and key across both definite rejections and ambiguous
// replies. Only a discarded acceptance establishes the replay expectation.
func submitCapacityRun(ctx context.Context, h poolSpec, key string, body []byte, simulateLostReply bool) (string, error) {
	const attempts = 3
	const responseLimit = 64 << 10
	lost := false
	for attempt := 1; attempt <= attempts; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, h.baseURL+"/v1/runs", bytes.NewReader(body))
		if err != nil {
			return "", err
		}
		req.Header.Set("Authorization", "Bearer "+publicToken)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Idempotency-Key", key)
		delay := time.Duration(attempt) * 25 * time.Millisecond
		resp, err := h.client.Do(req)
		if err == nil {
			accepted := resp.StatusCode == http.StatusAccepted || resp.StatusCode == http.StatusOK
			if accepted && simulateLostReply && !lost {
				_ = resp.Body.Close()
				lost = true
				continue
			}
			data, readErr := io.ReadAll(io.LimitReader(resp.Body, responseLimit+1))
			_ = resp.Body.Close()
			if !accepted {
				var reply publicapi.Error
				if readErr != nil || len(data) > responseLimit || strictjson.DecodeNonNull(data, &reply) != nil ||
					reply.Code == "" || reply.Message == "" || reply.RequestId == "" {
					return "", fmt.Errorf("invalid error response (HTTP %d)", resp.StatusCode)
				}
				if !reply.Retryable {
					return "", fmt.Errorf("rejected: HTTP %d %s", resp.StatusCode, reply.Code)
				}
				if after, ok := capacityRetryAfter(resp.Header.Get("Retry-After"), time.Now()); ok {
					delay = max(delay, after)
				}
			} else {
				if lost && resp.Header.Get("Idempotency-Replayed") != "true" {
					return "", fmt.Errorf("missing replay acknowledgement")
				}
				var reply runCreateResponse
				if readErr == nil && len(data) <= responseLimit && json.Unmarshal(data, &reply) == nil && reply.RunID != "" {
					return reply.RunID, nil
				}
			}
		}
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if attempt < attempts && !waitCapacityRetry(ctx, delay) {
			return "", ctx.Err()
		}
	}
	return "", fmt.Errorf("could not reconcile after %d attempts", attempts)
}

func verifyMixedCapacityBlock(t *testing.T, ctx context.Context, pool *pgxpool.Pool, store *runstore.PostgresStore, h poolSpec) {
	t.Helper()
	_, etag := getSchedulerSettings(t, h.client, h.baseURL)
	replaceSchedulerSettings(t, h.client, h.baseURL, etag, map[string]int{"fixture-a": 1, "fixture-b": 1})
	var ids []string
	defer h.gateway.releaseBarrier()
	defer func() {
		if !t.Failed() {
			return
		}
		h.gateway.releaseBarrier()
		cleanup, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		stopCapacityRuns(cleanup, h, ids)
	}()
	first := createCapacityRun(t, ctx, h, "artifact-report-fixture@1", "capacity-block-hold", nil, false, &ids)
	waitForGatewayInitialCalls(t, ctx, h.server, h.runtimes, h.gateway, 1)
	mixed := createCapacityRun(t, ctx, h, "fixture-mixed@1", "capacity-block-mixed", nil, false, &ids)
	waitForCapacityDeferral(t, ctx, pool, mixed)
	available := createCapacityRun(t, ctx, h, "fixture-b-only@1", "capacity-block-independent", nil, false, &ids)
	waitForGatewayInitialCalls(t, ctx, h.server, h.runtimes, h.gateway, 2)
	active, _ := activeAllocatedRuns(t, ctx, store, ids)
	if len(active) != 2 || !active[first] || !active[available] || active[mixed] {
		t.Fatal("mixed Stage held a partial allocation or blocked an unrelated profile")
	}
	h.gateway.releaseBarrier()
	waitForSchedulerRuns(t, ctx, h.server, h.runtimes, h.gateway, h.client, h.baseURL, ids)
	waitForSchedulerConcurrencyReleased(t, ctx, store, ids)
}

func capacityRetryAfter(value string, now time.Time) (time.Duration, bool) {
	if value == "" {
		return 0, false
	}
	if seconds, err := strconv.Atoi(value); err == nil && seconds >= 0 && seconds <= 86400 {
		return time.Duration(seconds) * time.Second, true
	}
	when, err := http.ParseTime(value)
	if err != nil {
		return 0, false
	}
	return max(0, when.Sub(now)), true
}

func waitCapacityRetry(ctx context.Context, delay time.Duration) bool {
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func capacityHeldCounts(t *testing.T, ctx context.Context, store *runstore.PostgresStore, ids []string, slotsPerStage int, byInstance map[string]int) (lanes, slots int) {
	t.Helper()
	for _, id := range ids {
		run, err := store.GetRun(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		stages, err := store.ListStageExecutions(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		live := 0
		for _, stage := range stages {
			as, err := store.ListStageAllocations(ctx, stage.StageExecutionID)
			if err != nil {
				t.Fatal(err)
			}
			for _, a := range as {
				if a.ReleaseCompletedAt == nil {
					live++
					if a.RuntimeAgentInstanceID == "" {
						t.Fatal("unattributed active allocation")
					}
					byInstance[a.RuntimeAgentInstanceID]++
				}
			}
		}
		if live == 0 {
			continue
		}
		if run.SchedulerClaim == nil || live != slotsPerStage {
			t.Fatalf("held fixture %s claim=%t slots=%d expected=%d", id, run.SchedulerClaim != nil, live, slotsPerStage)
		}
		lanes++
		slots += live
	}
	return lanes, slots
}

func waitForCapacityRelease(t *testing.T, ctx context.Context, store *runstore.PostgresStore, runs []capacitysmoke.Run, slotsPerStage int) {
	t.Helper()
	for {
		incomplete := false
		for i := range runs {
			item := &runs[i]
			run, err := store.GetRun(ctx, item.ID)
			if err != nil {
				t.Fatal(err)
			}
			if run.State != runstore.RunSucceeded || run.FinishedAt == nil {
				t.Fatalf("fixture Run %s failed terminal reconciliation: %s", item.ID, run.State)
			}
			item.Outcome = string(run.State)
			item.Terminal = run.FinishedAt
			stages, err := store.ListStageExecutions(ctx, item.ID)
			if err != nil || len(stages) != 1 {
				t.Fatalf("fixture Run %s stage count=%d, error=%v", item.ID, len(stages), err)
			}
			stage := stages[0]
			// AdmittedAt is admission evidence, not the moment admission first became possible.
			item.Accepted = &run.CreatedAt
			item.Active = stage.PlannerStartedAt
			allocations, err := store.ListStageAllocations(ctx, stage.StageExecutionID)
			if err != nil || len(allocations) != slotsPerStage {
				t.Fatalf("fixture Run %s durable allocations=%d want %d, error=%v", item.ID, len(allocations), slotsPerStage, err)
			}
			item.Released = nil
			for _, a := range allocations {
				if item.Reserved == nil || a.CreatedAt.Before(*item.Reserved) {
					first := a.CreatedAt
					item.Reserved = &first
				}
				if a.ReleaseCompletedAt == nil {
					incomplete = true
					continue
				}
				if item.Released == nil || a.ReleaseCompletedAt.After(*item.Released) {
					item.Released = a.ReleaseCompletedAt
				}
			}
			if run.SchedulerClaim != nil {
				incomplete = true
			}
		}
		if !incomplete {
			return
		}
		if !waitCapacityRetry(ctx, 25*time.Millisecond) {
			t.Fatal("fixture allocations or Scheduler claims did not drain before deadline")
		}
	}
}

func stopCapacityRuns(ctx context.Context, h poolSpec, ids []string) {
	for _, id := range ids {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, h.baseURL+"/v1/runs/"+url.PathEscape(id)+"/cancel", strings.NewReader(`{"reason":"capacity fixture cleanup"}`))
		if err != nil {
			continue
		}
		req.Header.Set("Authorization", "Bearer "+publicToken)
		req.Header.Set("Content-Type", "application/json")
		r, err := h.client.Do(req)
		if err == nil {
			r.Body.Close()
		}
		if ctx.Err() != nil {
			return
		}
	}
}

// Streamline tests use exactly the existing inert text-copy scripts, but infer
// the step from each request instead of sharing a mutable conversation counter.
func (g *schedulerConcurrencyGateway) serveCapacityStreamline(w http.ResponseWriter, r *http.Request, request map[string]any) bool {
	raw, _ := json.Marshal(request)
	planner := bytes.Contains(raw, []byte(streamlineGlobalMarker)) &&
		selectedTools(request, "add_subtask", "execute_current_subtask", "finish", "get_worker_tool_usage", "list_subtasks")
	worker := bytes.Contains(raw, []byte(streamlineWorkerMarker)) &&
		selectedTools(request, "read_artifact", "read_input", "write_text_artifact")
	if !planner && !worker {
		return false
	}
	var message map[string]any
	var reason string
	var err error
	if planner {
		step := 1
		if bytes.Contains(raw, []byte("streamline-planner-execute")) {
			step = 3
		} else if bytes.Contains(raw, []byte("streamline-planner-add")) {
			step = 2
		}
		if step == 1 && !g.awaitCapacityBarrier(r) {
			return true
		}
		message, reason, _, err = routingPlannerResponse("streamline-planner", step, request)
	} else {
		step := 1
		if bytes.Contains(raw, []byte("streamline-worker-write")) {
			step = 3
		} else if bytes.Contains(raw, []byte("streamline-worker-read")) {
			step = 2
		}
		message, reason, _, err = routingWorkerResponse("streamline-worker", step, request)
	}
	if err != nil {
		g.fail(w, http.StatusBadRequest, "invalid capacity Streamline fixture step")
		return true
	}
	g.respond(w, request, message, reason)
	return true
}
