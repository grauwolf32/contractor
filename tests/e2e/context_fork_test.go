//go:build e2e

package e2e

import (
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

func TestConversationFork(t *testing.T) {
	t.Run("author", func(t *testing.T) { exerciseFork(t, 2, true, "") })
	t.Run("fresh", func(t *testing.T) { exerciseFork(t, 3, false, "") })
	t.Run("missing", func(t *testing.T) { exerciseFork(t, 2, true, "missing") })
	t.Run("loss", func(t *testing.T) { exerciseFork(t, 2, true, "loss") })
	t.Run("cancel", func(t *testing.T) { exerciseFork(t, 2, true, "cancel") })
}

func forkDocumentFixture(t *testing.T, root string, n int, resume bool) {
	t.Helper()
	dir := filepath.Join(repoRoot(t), "testdata/context-fork")
	for _, role := range []string{"writer", "editor", "architect"} {
		for dest, src := range map[string]string{"agent-templates/fork-" + role + ".yaml": role + ".yaml", "instructions/fork-" + role + ".md": "fork-" + role + ".md"} {
			data, err := os.ReadFile(filepath.Join(dir, src))
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(filepath.Join(root, dest), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
	}
	b, err := os.ReadFile(filepath.Join(dir, "fork.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	// The process catalog has a larger policy window than the unit fixture.
	raw := strings.ReplaceAll(string(b), "32768", "25000000")
	if n != 2 {
		raw = strings.Replace(strings.Replace(raw, "count: 2, branches: [editor, architect]", fmt.Sprintf("count: %d, branches: [editor]", n), 1), "next: architect", "next: finish", 1)
		raw = raw[:strings.Index(raw, "    architect:\n")] + raw[strings.Index(raw, "    finish:\n"):]
	}
	if !resume {
		raw = strings.Replace(raw, "resume: true", "resume: false", 1)
		i := strings.Index(raw, "    finish:\n")
		raw = raw[:i] + strings.ReplaceAll(raw[i:], "writer: {template: fork_writer@1}", "writer: {template: fork_writer@1, namespace: final}")
		raw = strings.Replace(raw, "namespace: writer, name: report", "namespace: final, name: report", 1)
	}
	if err = os.WriteFile(filepath.Join(root, "workflows", "fork.yaml"), []byte(raw), 0600); err != nil {
		t.Fatal(err)
	}
}

func exerciseFork(t *testing.T, n int, resume bool, fault string) {
	measureFork(t, n, resume, fault, nil)
}

func measureFork(t *testing.T, n int, resume bool, fault string, probe *checkpointProbe) {
	t.Helper()
	master := filepath.Join(t.TempDir(), "master")
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(master, []byte(base64.StdEncoding.EncodeToString(key)), 0600); err != nil {
		t.Fatal(err)
	}
	read := func(name string) domainGatewayStep {
		return toolGatewayStep("read_input", fixedArguments(map[string]any{"name": name}))
	}
	write := func(name, body string) domainGatewayStep {
		return toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": name, "media_type": "text/plain", "text": body}))
	}
	finish := func(ns, name string) domainGatewayStep {
		return finalGatewayStep("Done", map[string]domainArtifactBinding{name: {namespace: ns, name: name}})
	}
	author := []string{"read_artifact", "write_text_artifact"}
	scripts := []domainGatewayStage{{name: "capture", tools: author, steps: []domainGatewayStep{read("source")}}}
	var pool *pgxpool.Pool
	ready := make(chan struct{})
	entered, proceed := make(chan struct{}), make(chan struct{})
	var first string
	var sizes []int64
	validate := func(i int, req map[string]any) error {
		<-ready
		body, _ := json.Marshal(req["messages"])
		text := string(body)
		if i <= n {
			if strings.Count(text, "Rivers run downhill.") != 1 || !strings.Contains(text, fmt.Sprintf("Branch %d of %d.", i, n)) || strings.Contains(text, "operationId") || strings.Contains(text, "private-review-") || strings.Contains(text, "Read the source before review") {
				return fmt.Errorf("incorrect quoted context at branch %d", i)
			}
		} else {
			if resume != (strings.Count(text, "Rivers run downhill.") == 1) || strings.Contains(text, "private-review-") {
				return fmt.Errorf("wrong join session")
			}
			prev := -1
			for j := 1; j <= n; j++ {
				pos := strings.Index(text, fmt.Sprintf("branch_%d", j))
				if pos <= prev {
					return fmt.Errorf("missing or reordered result %d", j)
				}
				prev = pos
			}
		}
		want := n + 1 - i
		if resume {
			want++
		}
		if want == 0 {
			return nil
		}
		var rev string
		var held, position int
		var size int64
		err := pool.QueryRow(t.Context(), `SELECT b.revision,b.hold_count,(r.worker_checkpoint#>>'{fork,position}')::int,octet_length(r.worker_checkpoint::text)
       FROM workflow_runs r JOIN artifact_binding_revisions b ON b.scope_id=r.run_id AND b.namespace='checkpoints'
       AND b.revision=r.worker_checkpoint#>>'{artifact,revision}' WHERE r.state='running'`).Scan(&rev, &held, &position, &size)
		if err != nil {
			return err
		}
		sizes = append(sizes, size)
		if first == "" {
			first = rev
		}
		if (fault == "cancel" || fault == "loss") && i == 1 {
			close(entered)
			select {
			case <-proceed:
			case <-time.After(30 * time.Second):
				return fmt.Errorf("branch interruption not sent")
			}
		}
		if position != i || rev != first || held != want {
			return fmt.Errorf("fork %d position=%d held=%d want=%d", i, position, held, want)
		}
		return nil
	}
	for i := 1; i <= n; i++ {
		ns := "editor"
		if i > 1 {
			ns = fmt.Sprintf("editor_%d", i)
			if n == 2 {
				ns = "architect"
			}
		}
		w := write("notes", fmt.Sprintf("private-review-%d", i))
		if fault == "missing" && i == n {
			w = finalGatewayStep("No review", nil)
		}
		w.validate = func(req map[string]any) error { return validate(i, req) }
		scripts = append(scripts, domainGatewayStage{name: ns, tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{w, finish(ns, "notes")}})
	}
	var steps []domainGatewayStep
	for i := 1; i <= n; i++ {
		op := read(fmt.Sprintf("branch_%d", i))
		if i == 1 {
			op.validate = func(req map[string]any) error { return validate(n+1, req) }
		}
		steps = append(steps, op)
	}
	report := write("report", "assembled after reviews")
	report.validate = func(req map[string]any) error {
		b, _ := json.Marshal(req["messages"])
		for i := 1; i <= n; i++ {
			if strings.Count(string(b), fmt.Sprintf("private-review-%d", i)) != 1 {
				return fmt.Errorf("review %d not read once", i)
			}
		}
		return nil
	}
	ns := "writer"
	if !resume {
		ns = "final"
	}
	scripts = append(scripts, domainGatewayStage{name: "finish", tools: author, steps: append(steps, report, finish(ns, "report"))})
	h := startDocumentHarness(t, scripts, false, 5*time.Minute, master, func(root string) { forkDocumentFixture(t, root, n, resume) }, func(h *findingsHarness) { probe.prepare(t, h) })
	var err error
	pool, err = pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	close(ready)
	src := uploadProjectArtifact(t, h.client, h.baseURL, "notes", "text/plain", []byte("Rivers run downhill."))
	create := func() string {
		return createWorkflowRunWithParameters(t, h.client, h.baseURL, "document-branches@1", "fork", src, map[string]string{})
	}
	id := create()
	defer func() {
		if !t.Failed() {
			return
		}
		var states string
		if err := pool.QueryRow(t.Context(), `SELECT coalesce(string_agg(stage_name||'='||state,',' ORDER BY created_at),'none') FROM stage_executions WHERE run_id=$1`, id).Scan(&states); err == nil {
			t.Logf("stage states %s", states)
		}
	}()
	op := runtimeOperations{t: t, client: h.client, baseURL: h.baseURL}
	wanted := "succeeded"
	if fault == "cancel" || fault == "loss" {
		select {
		case <-entered:
		case <-h.ctx.Done():
			t.Fatal("missing interruption point")
		}
		if fault == "loss" {
			if err := h.runtimeProcess.cmd.Process.Kill(); err != nil {
				t.Fatal(err)
			}
			close(proceed)
			h.restartRuntime()
			wanted = "failed"
		} else {
			op.request("POST", "/v1/runs/"+id+"/cancel", map[string]string{"reason": "cancel independent work"}, 202, nil)
			close(proceed)
			wanted = "cancelled"
		}
	} else if fault == "missing" {
		wanted = "failed"
	}
	status := waitForFindingsRun(t, h, id, wanted)
	var replay runCreateResponse
	data := op.request("POST", "/v1/runs", map[string]any{"workflow": "document-branches@1", "parameters": map[string]string{}, "artifacts": map[string]artifactRef{"source": src}}, 202, map[string]string{"Idempotency-Key": "fork"})
	if json.Unmarshal(data, &replay) != nil || replay.RunID != id || replay.State != wanted {
		t.Fatal("Run replay changed the completed attempt")
	}
	if fault == "" {
		result, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/artifacts/outputs/result")
		if len(status.Attempts) != n+2 || string(result) != "assembled after reviews" || h.gateway.Calls() != 3*n+3 {
			t.Fatalf("incorrect join: attempts=%d calls=%d", len(status.Attempts), h.gateway.Calls())
		}
	} else if len(status.Outputs) != 0 || len(status.Attempts) > n+1 || fault == "missing" && len(status.Attempts) != n+1 {
		t.Fatal("unexpected partial completion")
	}
	var released bool
	if err := pool.QueryRow(h.ctx, `SELECT worker_checkpoint IS NULL AND NOT EXISTS (SELECT FROM artifact_binding_revisions WHERE scope_id=$1 AND namespace='checkpoints' AND hold_count>0) FROM workflow_runs WHERE run_id=$1`, id).Scan(&released); err != nil || !released {
		t.Fatal("remaining checkpoint", err)
	}
	if probe != nil {
		probe.finish(t, h, pool, id, "")
	}
	t.Logf("branches=%d resume=%v slot=1 calls=%d metadata bytes=%v", n, resume, h.gateway.Calls(), sizes)
}
