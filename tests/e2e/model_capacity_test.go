//go:build e2e

package e2e

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

func waitForCapacityDeferral(t *testing.T, ctx context.Context, pool *pgxpool.Pool, id string) {
	t.Helper()
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	for {
		var deferred bool
		if err := pool.QueryRow(ctx, "SELECT scheduler_deferred FROM workflow_runs WHERE run_id=$1", id).Scan(&deferred); err != nil {
			t.Fatal(err)
		}
		if deferred {
			return
		}
		select {
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-tick.C:
		}
	}
}

// Use private manifests so the staged process exercises actual alias ownership
// without depending on which production models are deployed.
func stageCapacityCatalog(t *testing.T, root string) {
	t.Helper()
	read := func(p string) string {
		b, e := os.ReadFile(filepath.Join(root, p))
		if e != nil {
			t.Fatal(e)
		}
		return string(b)
	}
	write := func(p, s string) {
		if err := os.WriteFile(filepath.Join(root, p), []byte(s), 0600); err != nil {
			t.Fatal(err)
		}
	}
	const dir = "model-policies/"
	routes := map[string]any{}
	var models []any
	modelLine := regexp.MustCompile("(?m)^  model: .*")
	nameLine := regexp.MustCompile("(?m)^  name: .*")
	files, err := os.ReadDir(filepath.Join(root, dir))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		path := dir + f.Name()
		write(path, modelLine.ReplaceAllString(read(path), "  model: fixture/fixture-a@aaaaaaaaaaaaaaaa/worker"))
	}
	write(dir+"audit_completion_worker.yaml", nameLine.ReplaceAllString(read(dir+"worker.yaml"), "  name: audit_completion_worker"))
	for _, suffix := range []string{"a", "b"} {
		id := "fixture-" + suffix
		digest := strings.Repeat(suffix, 64)
		roles := map[string]string{}
		for role, file := range map[string]string{"worker": "worker", "planner": "planner", "compactor": "planner_compactor", "audit_completion_worker": "audit_completion_worker"} {
			name := role + "_fixture_" + suffix
			alias := "fixture/" + id + "@" + digest[:16] + "/" + role
			policy := nameLine.ReplaceAllString(read(dir+file+".yaml"), "  name: "+name)
			policy = modelLine.ReplaceAllString(policy, "  model: "+alias)
			if !strings.Contains(policy, "  contextWindowTokens:") {
				policy = strings.Replace(policy, "spec:\n", "spec:\n  contextWindowTokens: 131072\n", 1)
			}
			write(dir+name+".yaml", policy)
			routes[alias] = map[string]string{"profile": id, "role": role, "policy": name + "@1"}
			if role != "compactor" {
				roles[role] = name + "@1"
			}
		}
		models = append(models, map[string]any{"id": id, "digest": "sha256:" + digest, "upstreamModel": "fixture/" + id, "contextWindowTokens": 131072, "maxOutputTokens": 8192, "policies": roles})
	}
	catalog, err := json.Marshal(map[string]any{"schemaVersion": "2", "initialSelection": map[string]any{"defaultModel": "fixture-a", "roles": map[string]string{}}, "models": models, "inferenceRoutes": routes})
	if err != nil {
		t.Fatal(err)
	}
	write("model-selection.json", string(catalog))
	workflow := read("workflows/artifact_report.yaml")
	write("workflows/fixture_b.yaml", strings.NewReplacer("artifact-report-fixture", "fixture-b-only", "modelPolicy: worker@1", "modelPolicy: worker_fixture_b@1").Replace(workflow))
	compact := read("workflows/worker_compaction.yaml")
	_, block, ok := strings.Cut(compact, "template: compact_worker@1")
	if !ok {
		t.Fatal("missing compaction template")
	}
	block, _, ok = strings.Cut(block, "\n      context:")
	if !ok {
		t.Fatal("missing compaction settings")
	}
	write("workflows/fixture_mixed.yaml", strings.NewReplacer("artifact-report-fixture", "fixture-mixed", "modelPolicy: worker@1", "modelPolicy: worker@1\n      compactorModelPolicy: compactor_fixture_b@1", "template: artifact_builder@1", "template: artifact_builder@1"+block).Replace(workflow))
}
