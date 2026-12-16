//go:build e2e

package e2e

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

// One scripted input and one real slot. Time and RSS are observations only.
func TestConversationCheckpointMatrix(t *testing.T) {
	for _, mode := range []string{"live", "live-expire", "live-twice", "live-compact", "live-twice-expire"} {
		t.Run(mode, func(t *testing.T) {
			probe := &checkpointProbe{modes: []string{"ask"}}
			if strings.Contains(mode, "twice") {
				probe.modes = append(probe.modes, "ask")
			}
			if strings.HasSuffix(mode, "expire") {
				probe.modes[len(probe.modes)-1] = "resume"
			}
			measureQuestion(t, mode, probe)
		})
	}
	for _, tc := range []struct {
		name   string
		n      int
		resume bool
	}{{"fork", 8, true}, {"fresh", 1, false}} {
		t.Run(tc.name, func(t *testing.T) {
			modes := slices.Repeat([]string{"fork"}, tc.n)
			if tc.resume {
				modes = append(modes, "join")
			}
			measureFork(t, tc.n, tc.resume, "", &checkpointProbe{modes: modes})
		})
	}
}

type checkpointProbe struct {
	path    string
	modes   []string
	expired time.Time
}

// A deferred observer in the disposable schema sees only transaction-final
// counts, including short-lived closed revisions between maintenance passes.
// At most four bindings exist in the two-question fixture. No payload is copied.
func (p *checkpointProbe) prepare(t *testing.T, h *findingsHarness) {
	if p == nil {
		return
	}
	p.path = filepath.Join(t.TempDir(), "counts.json")
	h.checkpointProbePath = p.path
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	sql, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/checkpoint_probe.sql"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = pool.Exec(h.ctx, string(sql)); err != nil {
		t.Fatal(err)
	}
}

func peakRSS(t *testing.T, child *childProcess) int64 {
	child.stop(t)
	if exited, _ := child.exited(); !exited {
		t.Fatal("missing process exit")
	}
	rss := child.cmd.ProcessState.SysUsage().(*syscall.Rusage).Maxrss
	if runtime.GOOS != "darwin" {
		rss *= 1024
	}
	return rss
}

func (p *checkpointProbe) finish(t *testing.T, h *findingsHarness, pool *pgxpool.Pool, id, control string) {
	t.Helper()
	var live, orphan int64
	var matched bool
	var refs []string
	if err := pool.QueryRow(h.ctx, `SELECT max(live),max(orphan),bool_and(valid),array_agg(DISTINCT rev)
 FROM checkpoint_samples WHERE id=$1`, id).Scan(&live, &orphan, &matched, &refs); err != nil || !matched || live <= 0 || orphan <= 0 {
		t.Fatalf("storage mismatch live=%d orphan=%d valid=%v err=%v", live, orphan, matched, err)
	}
	want, uploads := 1, 1
	if len(p.modes) == 2 && p.modes[0] == "ask" {
		// Old and new manifests, the shared prefix and the new suffix.
		want, uploads = 4, 2
	}
	if len(refs) != want {
		t.Fatalf("expected %d stored revisions, got %d", want, len(refs))
	}
	// Wait for actual release and online collection without removing the retained Run.
	for {
		var settled bool
		if err := pool.QueryRow(h.ctx, `SELECT r.state='succeeded' AND r.worker_checkpoint IS NULL
      AND NOT EXISTS (SELECT FROM stage_allocations a JOIN stage_executions s USING(stage_execution_id)
       WHERE s.run_id=r.run_id AND a.release_completed_at IS NULL)
      AND NOT EXISTS (SELECT FROM artifact_binding_revisions WHERE scope_id=r.run_id AND namespace='checkpoints')
      AND NOT EXISTS (SELECT FROM checkpoint_samples c JOIN artifact_blobs b ON c.digest=b.sha256 WHERE c.id=r.run_id)
      AND (SELECT count(*) FROM artifact_retired_bindings WHERE scope_id=r.run_id AND namespace='checkpoints')=$2
      FROM workflow_runs r WHERE run_id=$1`, id, want).Scan(&settled); err != nil {
			t.Fatal(err)
		}
		if settled {
			break
		}
		select {
		case <-h.ctx.Done():
			t.Fatal("missing release or collection", h.ctx.Err())
		case <-time.After(250 * time.Millisecond):
		}
	}
	for _, run := range []string{id, control} {
		if run == "" {
			continue
		}
		var allocations, calls, tokens int
		var occupancy int64
		var released time.Time
		err := pool.QueryRow(h.ctx, `SELECT count(*),min(a.release_completed_at),
      (extract(epoch from sum(a.release_completed_at-a.created_at))*1000)::bigint,
      (r.llm_cost->>'calls')::int,
      (SELECT sum((g#>>'{total,value}')::int) FROM jsonb_each(r.llm_cost#>'{usage,groups}') AS u(k,g))
      FROM stage_allocations a JOIN stage_executions s USING(stage_execution_id) JOIN workflow_runs r ON r.run_id=s.run_id
      WHERE r.run_id=$1 GROUP BY r.run_id`, run).Scan(&allocations, &released, &occupancy, &calls, &tokens)
		if err != nil || calls <= 0 || tokens <= 0 {
			t.Fatal("missing accounting", err)
		}
		t.Logf("control=%t allocations=%d occupiedMs=%d calls=%d tokens=%d", run == control, allocations, occupancy, calls, tokens)
		if run == id && !p.expired.IsZero() {
			t.Logf("forcedExpiryToAckMs=%d", released.Sub(p.expired).Milliseconds())
		}
	}
	runtimeRSS, serverRSS := peakRSS(t, h.runtimeProcess), peakRSS(t, h.server)
	data, err := os.ReadFile(p.path)
	if err != nil {
		t.Fatal(err)
	}
	var events []struct {
		Kind, Mode, Revision string
		Size                 int
	}
	if err = json.Unmarshal(data, &events); err != nil {
		t.Fatal(err)
	}
	var logical, upload, download []int
	var modes []string
	var written string
	for _, e := range events {
		if e.Size <= 0 || (e.Kind != "logical" && !slices.Contains(refs, e.Revision)) {
			t.Fatal("unknown checkpoint transfer")
		}
		switch e.Kind {
		case "logical":
			logical = append(logical, e.Size)
		case "write":
			if e.Mode != "capture" && e.Mode != "ask" || (e.Mode == "capture") != (p.modes[0] == "fork") {
				t.Fatal("wrong capture assignment")
			}
			upload = append(upload, e.Size)
			written = e.Revision
		case "read":
			if written != e.Revision {
				t.Fatal("read outside the approved generation")
			}
			if e.Mode == "ask" && (len(logical) == 0 || e.Size >= logical[len(logical)-1]) {
				t.Fatal("local response included full history")
			}
			modes = append(modes, e.Mode)
			download = append(download, e.Size)
		default:
			t.Fatal("unknown event")
		}
	}
	t.Logf("logical=%v uploaded=%v downloaded=%v modes=%v live=%d orphan=%d runtimeRSS=%d serverRSS=%d", logical, upload, download, modes, live, orphan, runtimeRSS, serverRSS)
	if len(logical) != len(upload) || len(upload) != uploads || !slices.Equal(modes, p.modes) {
		t.Fatal("unexpected transfers")
	}
	if uploads == 2 && upload[1] >= logical[1] {
		t.Fatal("prefix was re-uploaded")
	}
}
