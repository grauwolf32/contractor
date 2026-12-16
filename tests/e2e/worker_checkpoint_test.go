//go:build e2e

package e2e

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestLiveAuthor(t *testing.T) {
	for _, mode := range []string{"live", "live-expire", "live-restart", "live-twice", "live-compact", "live-twice-expire", "live-runtime", "live-twice-runtime", "live-queue"} {
		t.Run(mode, func(t *testing.T) { workerQuestionProcess(t, mode) })
	}
}

func TestWorkerAskHumanAcrossProductionProcesses(t *testing.T) {
	workerQuestionProcess(t, "ordinary")
}

func TestCompactedWorkerResume(t *testing.T) {
	workerQuestionProcess(t, "compact")
}

func TestRepeatedHumanInput(t *testing.T) {
	workerQuestionProcess(t, "twice")
}

func TestCheckpointFaults(t *testing.T) {
	workerQuestionProcess(t, "faults")
}

func TestTemporaryArtifactMaintenance(t *testing.T) {
	workerQuestionProcess(t, "maintenance")
}

func workerQuestionProcess(t *testing.T, mode string) {
	measureQuestion(t, mode, nil)
}

func measureQuestion(t *testing.T, mode string, probe *checkpointProbe) {
	faults := mode == "faults"
	live := strings.HasPrefix(mode, "live")
	twice := strings.Contains(mode, "twice")
	compact := strings.Contains(mode, "compact")
	// Exercise ServerConfig defaults and overrides with the identical Workflow.
	const holdEnv = "CONTRACTOR_SCHEDULER_ASK_HUMAN_HOLD"
	hold := 5 * time.Minute
	switch {
	case !live:
		t.Setenv(holdEnv, "0s")
	case compact:
		hold = 90*time.Second + 123*time.Microsecond
		t.Setenv(holdEnv, hold.String())
	default:
		t.Setenv(holdEnv, "")
	}
	direct := !live || mode == "live-expire"
	runtimeLost := strings.HasSuffix(mode, "-runtime")
	cold := runtimeLost || mode == "live-expire" || mode == "live-restart" || mode == "live-twice-expire" || mode == "live-queue"
	priorCalls := 3
	if !direct {
		priorCalls = 0
	}
	master := filepath.Join(t.TempDir(), "master")
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(master, []byte(base64.StdEncoding.EncodeToString(key)), 0600); err != nil {
		t.Fatal(err)
	}
	read := toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "inputs", "name": "source"}))
	question := toolGatewayStep("ask_human", fixedArguments(map[string]any{"question": "How should the river report be formatted?"}))
	write := func(text string) domainGatewayStep {
		return toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "copied", "media_type": "text/plain", "text": text}))
	}
	finish := finalGatewayStep("Done", map[string]domainArtifactBinding{"copied": {namespace: "builder", name: "copied"}})
	author := []string{"ask_human", "read_artifact", "write_text_artifact"}
	expectedReport := "# Rivers\n\nRivers run downhill.\n\n" + `{"subject":"Rivers","direction":"downhill"}`
	report := write(expectedReport)
	report.validate = func(req map[string]any) error {
		body, _ := json.Marshal(req["messages"])
		for _, want := range []string{"Rivers run downhill.", "How should the river report be formatted?", "both", "ask_human"} {
			if strings.Count(string(body), want) != 1 {
				return fmt.Errorf("expected exactly one %s", want)
			}
		}
		if strings.Contains(string(body), "conversation-") {
			return fmt.Errorf("leaked binding")
		}
		return nil
	}
	scripts := []domainGatewayStage{
		{name: "ask", tools: author, steps: []domainGatewayStep{read, question}},
		{name: "direct", tools: author, steps: []domainGatewayStep{read, write("Direct report"), finish}},
		{name: "resume", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{report, finish}},
	}
	beforeWait, total, attempts := 2, 7, 3
	const nextQuestion = "Which format should the appendix use?"
	if twice {
		total, attempts = 8, 5
		second := toolGatewayStep("ask_human", fixedArguments(map[string]any{"question": nextQuestion}))
		second.validate = report.validate
		expectedReport += "\n\n## Appendix\n\n- Direction: downhill"
		report = write(expectedReport)
		report.validate = func(req map[string]any) error {
			// After two replies there must be two distinct tool calls.
			body, _ := json.Marshal(req["messages"])
			for _, want := range []string{"Rivers run downhill.", "How should the river report be formatted?", nextQuestion, "both", "markdown"} {
				if strings.Count(string(body), want) != 1 {
					return fmt.Errorf("incorrect restored history for %s", want)
				}
			}
			if strings.Count(string(body), "ask_human") != 2 {
				return fmt.Errorf("incorrect question count")
			}
			return nil
		}
		scripts[2].name = "follow-up"
		scripts[2].tools = author
		scripts[2].steps = []domainGatewayStep{second}
		scripts = append(scripts, domainGatewayStage{name: "finish", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{report, finish}})
	}
	if compact {
		beforeWait, total = 4, 12
		history := func(group int) domainGatewayStep {
			return toolGatewayStep("read_context_history", fixedArguments(map[string]any{"group": group}))
		}
		input := toolGatewayStep("read_input", fixedArguments(map[string]any{"name": "source"}))
		for i := range scripts {
			scripts[i].tools = append(scripts[i].tools, "read_context_history")
		}
		scripts[0].steps = []domainGatewayStep{read, input, read, question}
		first := history(1)
		first.validate = report.validate
		again := input
		again.validate = func(req map[string]any) error {
			body, _ := json.Marshal(req["messages"])
			if strings.Count(string(body), "Rivers run downhill.") != 3 || !strings.Contains(string(body), "lastCompactedGroup") {
				return fmt.Errorf("missing restored pages")
			}
			return nil
		}
		later := history(4)
		later.validate = func(req map[string]any) error {
			body, _ := json.Marshal(req["messages"])
			if !strings.Contains(string(body), "Context checkpoint 2") || strings.Contains(string(body), "both") {
				return fmt.Errorf("unexpected second projection")
			}
			return nil
		}
		report.validate = func(req map[string]any) error {
			body, _ := json.Marshal(req["messages"])
			if strings.Count(string(body), "both") != 1 || !strings.Contains(string(body), "operationId") {
				return fmt.Errorf("missing external response in archive")
			}
			return nil
		}
		scripts[2].steps = []domainGatewayStep{first, again, later, report, finish}
	}
	if !direct {
		scripts = append(scripts[:1], scripts[2:]...)
		total -= 3
		attempts = 1
		if cold {
			attempts = 3
		}
	}
	h := startDocumentHarness(t, scripts, false, 9*time.Minute, master, func(root string) {
		for dir, file := range map[string]string{"instructions": "question-writer.md", "agent-templates": "question-writer.yaml", "workflows": "author.yaml"} {
			data, err := os.ReadFile(filepath.Join(repoRoot(t), "testdata/human-input", file))
			if err != nil {
				t.Fatal(err)
			}
			if twice && dir == "workflows" {
				data = []byte(strings.Replace(string(data), "askHuman: {", "askHuman: {maxQuestions: 2, ", 1))
			}
			if compact && dir == "workflows" {
				data = []byte(strings.NewReplacer("modelPolicy: worker@1", "modelPolicy: portable@1\n      compactorModelPolicy: compactor@1",
					"template: question_writer@1", `template: question_writer@1
          contextManagement:
            strategy: compact@1
            includeReasoning: false
            instructions: {ref: instructions/worker-compaction.md}
            contextWindowRatio: 0.5
            keepRecentGroups: 1
            maxCompactions: 4`).Replace(string(data)))
				policy, err := os.ReadFile(filepath.Join(root, "model-policies", "worker.yaml"))
				if err != nil {
					t.Fatal(err)
				}
				portable := regexp.MustCompile(`(?m)^  maxToolCalls: [0-9]+$`).ReplaceAllString(strings.Replace(string(policy), "name: worker", "name: portable", 1), "  maxToolCalls: 3")
				if !strings.Contains(portable, "  maxToolCalls: 3\n") {
					t.Fatal("missing authored tool window")
				}
				if err := os.WriteFile(filepath.Join(root, "model-policies", "portable.yaml"), []byte(portable), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if err = os.WriteFile(filepath.Join(root, dir, file), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
	}, func(h *findingsHarness) {
		probe.prepare(t, h)
		if compact {
			h.gateway.mu.Lock()
			h.gateway.compactSummary = "Retain the source."
			h.gateway.mu.Unlock()
		}
	})
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	src := uploadProjectArtifact(t, h.client, h.baseURL, "notes", "text/plain", []byte("Rivers run downhill."))
	create := func(key string) string {
		return createWorkflowRunWithParameters(t, h.client, h.baseURL, "ask-author@1", key, src, map[string]string{})
	}
	id := create("paused")
	var state runStatus
	for {
		if err := auditProgramTryGET(h.ctx, h.client, h.baseURL+"/v1/runs/"+id, &state); err == nil {
			if state.AwaitingInput {
				break
			}
			if state.State == "failed" || state.State == "succeeded" {
				t.Fatalf("expected owner wait, got %s after %d calls", state.State, h.gateway.Calls())
			}
		}
		select {
		case <-h.ctx.Done():
			t.Fatal(h.ctx.Err())
		case <-time.After(100 * time.Millisecond):
		}
	}
	if state.HumanInput == nil || state.HumanInput.Question != "How should the river report be formatted?" || len(state.Outputs) != 0 || h.gateway.Calls() != beforeWait {
		t.Fatal("unexpected question or early report")
	}
	check := func(run string, count, held int) {
		t.Helper()
		var n, holds int
		if err := pool.QueryRow(h.ctx, `SELECT count(*),coalesce(sum(hold_count),0) FROM artifact_binding_revisions WHERE scope_kind='run' AND scope_id=$1 AND namespace='checkpoints'`, run).Scan(&n, &holds); err != nil || n != count || holds != held {
			t.Fatalf("revisions=%d holds=%d err=%v", n, holds, err)
		}
	}
	if compact {
		h.gateway.mu.Lock()
		count := h.gateway.compactions
		h.gateway.mu.Unlock()
		if count != 1 {
			t.Fatalf("expected one compaction before the question, got %d", count)
		}
	}
	remaining := func() int64 {
		var us int64
		if err := pool.QueryRow(h.ctx, `SELECT input_remaining_us FROM workflow_runs WHERE run_id=$1`, id).Scan(&us); err != nil {
			t.Fatal(err)
		}
		return us
	}
	var allowance int64
	if twice {
		allowance = remaining()
		check(id, 2, 2)
	} else {
		check(id, 1, 1)
	}
	expire := func() {
		t.Helper()
		var forced time.Time
		err := pool.QueryRow(h.ctx, `UPDATE workflow_runs SET worker_checkpoint=jsonb_set(worker_checkpoint,'{holdUntilUs}','1'::jsonb)
            WHERE run_id=$1 AND worker_checkpoint->>'phase'='holding' RETURNING statement_timestamp()`, id).Scan(&forced)
		if err != nil {
			t.Fatal("missing held author", err)
		}
		if probe != nil {
			probe.expired = forced
		}
	}
	var original string
	if live {
		var delta int64
		err = pool.QueryRow(h.ctx, `SELECT a.allocation_id,(extract(epoch from r.input_expires_at)*1000000)::bigint-(r.worker_checkpoint->>'holdUntilUs')::bigint
        FROM workflow_runs r JOIN stage_allocations a ON a.allocation_id=r.worker_checkpoint->>'allocation'
        WHERE r.run_id=$1 AND r.worker_checkpoint->>'phase'='holding' AND a.release_attempted_at IS NULL AND r.input_active_until IS NULL`, id).Scan(&original, &delta)
		if err != nil || delta != (time.Hour-hold).Microseconds() {
			t.Fatalf("hold mismatch %d, %v", delta, err)
		}
		if mode == "live-expire" {
			expire()
		}
	}
	var other string
	if direct {
		other = create("direct")
		waitForFindingsRun(t, h, other, "succeeded")
		check(other, 0, 0)
	}
	runs := runstore.NewPostgresStore(pool, nil)
	waiting, err := runs.GetRun(h.ctx, id)
	if err != nil || waiting.WorkerCheckpoint == nil {
		t.Fatal("missing waiting generation", err)
	}
	var pause runstore.OwnerQueueControl
	if mode == "live-queue" {
		pause, err = runs.UpdateOwnerQueueControl(h.ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: waiting.OwnerID, Paused: true})
		if err != nil {
			t.Fatal(err)
		}
	}
	if faults {
		pause, err = runs.UpdateOwnerQueueControl(h.ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: waiting.OwnerID, Paused: true})
		if err != nil {
			t.Fatal(err)
		}
		h.restartServer()
		check(id, 1, 1)
		checkQuestionBackup(t, h.ctx, pool, key, waiting)
	}
	if mode == "live-restart" {
		t.Setenv(holdEnv, "0s")
		h.restartServer()
		reloaded, err := runs.GetRun(h.ctx, id)
		if err != nil || reloaded.WorkerCheckpoint == nil || reloaded.WorkerCheckpoint.HoldUntilUS != waiting.WorkerCheckpoint.HoldUntilUS {
			t.Fatal("restart changed hold", err)
		}
	} else if compact && !live {
		h.restartServer()
	}
	if runtimeLost || (!twice && !live) {
		h.restartRuntime()
	}
	var releaseCollection func()
	if mode == "maintenance" {
		// Lock only the current binding. The last holder can close the revision,
		// while online collection must skip it until the replacement Server runs.
		tx, err := pool.Begin(h.ctx)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = tx.Rollback(context.Background()) }()
		var name string
		if err = tx.QueryRow(h.ctx, `SELECT name FROM artifact_bindings WHERE scope_kind='run' AND scope_id=$1 AND namespace='checkpoints' FOR UPDATE`, id).Scan(&name); err != nil {
			t.Fatal(err)
		}
		releaseCollection = func() {
			if err := tx.Rollback(h.ctx); err != nil {
				t.Fatal(err)
			}
		}
	}
	op := runtimeOperations{t: t, client: h.client, baseURL: h.baseURL}
	reply := runstore.InputReply{RequestID: state.HumanInput.RequestID, Choice: "both"}
	for attempt := range 2 {
		if faults && attempt == 1 {
			h.restartServer()
			accepted, err := runs.GetRun(h.ctx, id)
			if err != nil || accepted.InputAnsweredAt == nil || accepted.AwaitingInput || accepted.WorkerCheckpoint == nil || !accepted.WorkerCheckpoint.Artifact.SameExact(waiting.WorkerCheckpoint.Artifact) || h.gateway.Calls() != 5 {
				t.Fatal("decision or pin lost under pause", err)
			}
			check(id, 1, 1)
		}
		op.request("POST", "/v1/runs/"+id+"/input", reply, 200, map[string]string{"Idempotency-Key": "report-format"})
	}
	if mode == "live-queue" {
		expire()
		for {
			var released, stillPaused bool
			if err = pool.QueryRow(h.ctx, `SELECT a.release_completed_at IS NOT NULL,r.input_active_until IS NULL FROM stage_allocations a JOIN stage_executions s USING(stage_execution_id) JOIN workflow_runs r ON r.run_id=s.run_id WHERE a.allocation_id=$1`, original).Scan(&released, &stillPaused); err != nil || !stillPaused || h.gateway.Calls() != beforeWait {
				t.Fatal("answer ran during Queue Pause", err)
			}
			if released {
				break
			}
			select {
			case <-h.ctx.Done():
				t.Fatal(h.ctx.Err())
			case <-time.After(100 * time.Millisecond):
			}
		}
	}
	if faults || mode == "live-queue" {
		if _, err = runs.UpdateOwnerQueueControl(h.ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: waiting.OwnerID, ExpectedRevision: pause.Revision}); err != nil {
			t.Fatal(err)
		}
	}
	if twice {
		first := waiting.WorkerCheckpoint
		var next runStatus
		for {
			next = runStatus{}
			if err := auditProgramTryGET(h.ctx, h.client, h.baseURL+"/v1/runs/"+id, &next); err == nil {
				if next.AwaitingInput && next.HumanInput != nil && next.HumanInput.RequestID != reply.RequestID {
					break
				}
				if next.State == "failed" || next.State == "succeeded" {
					t.Fatalf("expected second wait, got %s after %d calls, errors %v", next.State, h.gateway.Calls(), h.gateway.Failures())
				}
			}
			select {
			case <-h.ctx.Done():
				t.Fatal(h.ctx.Err())
			case <-time.After(100 * time.Millisecond):
			}
		}
		if next.HumanInput.Question != nextQuestion || len(next.Outputs) != 0 || h.gateway.Calls() != 3+priorCalls {
			t.Fatal("unexpected second question")
		}
		current, err := runs.GetRun(h.ctx, id)
		if err != nil || current.WorkerCheckpoint == nil || len(first.Parts) != 1 || len(current.WorkerCheckpoint.Parts) != 2 || !first.Parts[0].SameExact(current.WorkerCheckpoint.Parts[0]) || first.Artifact.SameExact(current.WorkerCheckpoint.Artifact) {
			t.Fatal("expected a shared prefix and a new root", err)
		}
		if remaining() >= allowance {
			t.Fatal("renewed author budget")
		}
		op.request("POST", "/v1/runs/"+id+"/input", reply, 200, map[string]string{"Idempotency-Key": "report-format"})
		op.request("POST", "/v1/runs/"+id+"/input", reply, 409, map[string]string{"Idempotency-Key": "stale-format"})
		if !live {
			h.restartServer()
			h.restartRuntime()
		} else if mode == "live-twice-expire" {
			expire()
		}
		for {
			var retired bool
			if err := pool.QueryRow(h.ctx, `SELECT EXISTS(SELECT 1 FROM artifact_retired_bindings WHERE scope_id=$1 AND namespace='checkpoints' AND name=$2)`, id, first.Artifact.Name).Scan(&retired); err != nil {
				t.Fatal(err)
			}
			if retired {
				break
			}
			select {
			case <-h.ctx.Done():
				t.Fatal(h.ctx.Err())
			case <-time.After(100 * time.Millisecond):
			}
		}
		check(id, 3, 3)
		reply2 := runstore.InputReply{RequestID: next.HumanInput.RequestID, Choice: "markdown"}
		for range 2 {
			op.request("POST", "/v1/runs/"+id+"/input", reply2, 200, map[string]string{"Idempotency-Key": "appendix-format"})
		}
	}
	status := waitForFindingsRun(t, h, id, "succeeded")
	if live {
		var n, kept int
		want := 1
		if cold {
			want = 2
		}
		if err = pool.QueryRow(h.ctx, `SELECT count(DISTINCT allocation_id),count(*) FILTER(WHERE allocation_id=$2) FROM stage_allocations JOIN stage_executions USING(stage_execution_id) WHERE run_id=$1`, id, original).Scan(&n, &kept); err != nil || n != want || kept != 1 {
			t.Fatalf("allocations %d, original %d, %v", n, kept, err)
		}
	}
	// A maintenance pass can run immediately after the terminal commit.
	var holds int
	if err := pool.QueryRow(h.ctx, `SELECT coalesce(sum(hold_count),0) FROM artifact_binding_revisions WHERE scope_id=$1 AND namespace='checkpoints'`, id).Scan(&holds); err != nil || holds != 0 {
		t.Fatal("terminal hold", err)
	}
	if releaseCollection != nil {
		var closed bool
		if err := pool.QueryRow(h.ctx, `SELECT temporary AND closed_at IS NOT NULL FROM artifact_binding_revisions WHERE scope_id=$1 AND namespace='checkpoints'`, id).Scan(&closed); err != nil || !closed {
			t.Fatal("snapshot not closed", err)
		}
		if _, err = runs.UpdateOwnerQueueControl(h.ctx, runstore.UpdateOwnerQueueControlParams{OwnerID: waiting.OwnerID, Paused: true}); err != nil {
			t.Fatal(err)
		}
		h.restartServer()
		releaseCollection()
		for {
			var retired bool
			if err := pool.QueryRow(h.ctx, `SELECT EXISTS(SELECT 1 FROM artifact_retired_bindings WHERE scope_id=$1 AND namespace='checkpoints')`, id).Scan(&retired); err != nil {
				t.Fatal(err)
			}
			if retired {
				break
			}
			select {
			case <-h.ctx.Done():
				t.Fatal(h.ctx.Err())
			case <-time.After(100 * time.Millisecond):
			}
		}
		check(id, 0, 0)
	}
	result, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/artifacts/outputs/result")
	if string(result) != expectedReport || h.gateway.Calls() != total || len(status.Outputs) != 1 || len(status.Attempts) != attempts {
		t.Fatalf("author report matched=%t calls=%d want %d outputs=%d attempts=%d want %d", string(result) == expectedReport, h.gateway.Calls(), total, len(status.Outputs), len(status.Attempts), attempts)
	}
	if compact {
		h.gateway.mu.Lock()
		count := h.gateway.compactions
		h.gateway.mu.Unlock()
		if count != 2 {
			t.Fatalf("expected two compactions, got %d", count)
		}
	}
	if faults {
		op.request("POST", "/v1/runs/"+id+"/input", reply, 200, map[string]string{"Idempotency-Key": "report-format"})
		var cleared bool
		if err := pool.QueryRow(h.ctx, `SELECT input_body IS NULL AND input_key_id IS NULL AND worker_checkpoint IS NULL AND input_answered_at IS NOT NULL FROM workflow_runs WHERE run_id=$1`, id).Scan(&cleared); err != nil || !cleared {
			t.Fatal("terminal decision not erased", err)
		}
		op.request("DELETE", "/v1/runs/"+id, nil, 204, nil)
		check(id, 0, 0)
		var receipts int
		if err := pool.QueryRow(h.ctx, `SELECT count(*) FROM mutation_receipts WHERE run_id=$1`, id).Scan(&receipts); err != nil || receipts != 0 {
			t.Fatal("retained receipt", err)
		}
		preserved, _ := download(t, h.client, h.baseURL+"/v1/runs/"+other+"/artifacts/outputs/result")
		if string(preserved) != "Direct report" {
			t.Fatal("unrelated report changed")
		}
	}
	if probe != nil {
		probe.finish(t, h, pool, id, other)
	}
}

// Restore the actual process database into a second empty disposable database.
// No service keys or production connections are used for either database.
func checkQuestionBackup(t *testing.T, ctx context.Context, pool *pgxpool.Pool, key []byte, waiting runstore.WorkflowRun) {
	t.Helper()
	restore, err := pgxpool.New(ctx, isolatedDatabase(t, ctx, os.Getenv("CONTRACTOR_TEST_DATABASE_URL")))
	if err != nil {
		t.Fatal(err)
	}
	defer restore.Close()
	dump := filepath.Join(t.TempDir(), "waiting.dump")
	pg := func(db *pgxpool.Pool, name string, args ...string) {
		t.Helper()
		v := db.Config().ConnConfig
		c := exec.CommandContext(ctx, name, args...)
		c.Env = []string{"PGDATABASE=" + v.Database, "PGUSER=" + v.User, "PGHOST=" + v.Host, "PGPORT=" + strconv.Itoa(int(v.Port)), "PGPASSWORD=" + v.Password}
		if err := c.Run(); err != nil {
			t.Fatalf("%s failed: %v", name, err)
		}
	}
	pg(pool, "pg_dump", "--format=custom", "--no-owner", "--file", dump)
	pg(restore, "pg_restore", "--dbname", restore.Config().ConnConfig.Database, "--single-transaction", "--no-owner", dump)
	store := runstore.NewPostgresStore(restore, nil)
	for _, good := range []bool{false, true} {
		raw := append([]byte(nil), key...)
		if !good {
			raw[0] ^= 1
		}
		cipher, err := credentials.NewTokenCipher(raw)
		if err != nil {
			t.Fatal(err)
		}
		s := store.WithInputCipher(cipher)
		verify := s.VerifyInputKey(ctx)
		q, err := s.PendingInput(ctx, waiting.OwnerID, waiting.RunID)
		if !good {
			if !errors.Is(verify, runstore.ErrInputUnavailable) || !errors.Is(err, runstore.ErrInputUnavailable) || q != nil {
				t.Fatal("wrong key accepted")
			}
			continue
		}
		if verify != nil || err != nil || q.Question != "How should the river report be formatted?" {
			t.Fatal("question recovery", verify, err)
		}
		r, err := s.GetRun(ctx, waiting.RunID)
		if err != nil || r.WorkerCheckpoint == nil || !r.WorkerCheckpoint.Artifact.SameExact(waiting.WorkerCheckpoint.Artifact) || r.WorkerCheckpoint.DeadlineUS != waiting.WorkerCheckpoint.DeadlineUS {
			t.Fatal("restored generation changed", err)
		}
		var n int
		if err := restore.QueryRow(ctx, `SELECT hold_count FROM artifact_binding_revisions WHERE scope_id=$1 AND namespace='checkpoints'`, waiting.RunID).Scan(&n); err != nil || n != 1 {
			t.Fatal("missing restored hold", err)
		}
	}
}
