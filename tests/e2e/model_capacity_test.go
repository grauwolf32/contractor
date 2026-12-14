//go:build e2e

package e2e

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/settingsstore"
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

// Local auth bootstraps one principal. Seed the second through ordinary
// store operations with independent input lineage and the same pinned route.
func submitOtherOwner(t *testing.T, ctx context.Context, pool *pgxpool.Pool, store *runstore.PostgresStore, first string) string {
	t.Helper()
	r, err := store.GetRun(ctx, first)
	if err != nil {
		t.Fatal(err)
	}
	const owner = "capacity-second"
	const id = "run-capacity-second"
	if r.OwnerID == owner {
		t.Fatal("owners must differ")
	}
	svc := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	input, err := svc.User(owner)
	if err != nil {
		t.Fatal(err)
	}
	written, err := input.Write(ctx, contracts.ArtifactRef{Namespace: "sources", Name: "source"}, artifacts.Payload{MediaType: e2eMediaType, Data: []byte(e2eInput)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	_, err = runstoretest.CreateRun(ctx, store, runstore.CreateRunParams{RunID: id, OwnerID: owner, WorkflowName: r.WorkflowName, WorkflowVersion: r.WorkflowVersion, WorkflowSchemaVersion: r.WorkflowSchemaVersion, WorkflowSnapshot: r.WorkflowSnapshot, LaneClass: r.SchedulerLaneClass, RuntimeConfig: r.RuntimeConfig, Parameters: r.Parameters})
	if err != nil {
		t.Fatal(err)
	}
	from, err := artifacts.UserScope(owner)
	if err != nil {
		t.Fatal(err)
	}
	to, err := artifacts.RunScope(id)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = svc.Fork(ctx, artifacts.Fork{Kind: artifacts.LineageInputFork, Source: from, SourceRef: written.Ref, Target: to, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: "source"}}); err != nil {
		t.Fatal(err)
	}
	if _, err = store.TransitionRun(ctx, id, runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"}); err != nil {
		t.Fatal(err)
	}
	return id
}

type capacityPreview struct {
	ProjectRevision string `json:"projectRevision"`
	Digest          string `json:"digest"`
	Profiles        map[string]struct {
		Base []string `json:"base"`
	} `json:"profiles"`
}

func checkedProjectRun(t *testing.T, o *runtimeOperations, id, choice, workflow, key string) string {
	t.Helper()
	root := "/v1/projects/" + id
	input := uploadProjectScopeArtifact(t, o.client, o.baseURL, id, "sources", key, e2eMediaType, []byte(e2eInput))
	preview := func() capacityPreview {
		var v capacityPreview
		auditProgramGET(t, o.client, o.baseURL+root+"/model-selection?workflow="+workflow+"@1", &v)
		if v.Digest == "" {
			t.Fatal("missing review")
		}
		return v
	}
	old := preview()
	o.request("PATCH", root, map[string]string{"modelId": choice}, 200, map[string]string{"If-Match": fmt.Sprintf("%q", old.ProjectRevision)})
	body := map[string]any{"expectedModelSelectionDigest": old.Digest, "workflow": workflow + "@1", "artifacts": map[string]artifactRef{"source": input}}
	o.request("POST", root+"/runs", body, 412, map[string]string{"Idempotency-Key": key})
	v := preview()
	if len(v.Profiles[choice].Base) == 0 || v.Digest == old.Digest {
		t.Fatal(v)
	}
	if workflow == "fixture-mixed" && len(v.Profiles) != 2 {
		t.Fatal(v)
	}
	body["expectedModelSelectionDigest"] = v.Digest
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	return postProjectRun(t, o.client, o.baseURL, id, key, raw, false)
}

func assertCapacityBlocker(t *testing.T, o *runtimeOperations, id string) {
	t.Helper()
	var status struct {
		Capacity *settingsstore.CapacityObservation `json:"schedulerCapacity"`
	}
	auditProgramGET(t, o.client, o.baseURL+"/v1/operations/snapshot", &status)
	v := status.Capacity
	if v == nil || v.Profiles["fixture-a"].Occupied != 1 || v.Profiles["fixture-b"].Occupied != 1 || v.Profiles["fixture-a"].BlockedRunID != id || v.Profiles["fixture-b"].BlockedRunID != "" {
		t.Fatalf("inconsistent observation %+v", v)
	}
}

// A deterministic Audit child must finish even while both Runtime slots
// are blocked on the scripted Gateway. Its review contains no model.
func checkModelFreeAudit(t *testing.T, ctx context.Context, o *runtimeOperations, id string) {
	t.Helper()
	root := "/v1/projects/" + id
	var preview capacityPreview
	auditProgramGET(t, o.client, o.baseURL+root+"/model-selection?auditProfile=document-review@1", &preview)
	if len(preview.Profiles) != 0 || preview.Digest == "" {
		t.Fatal(preview)
	}
	inputs := map[string]artifactRef{}
	for name, data := range map[string]string{"base": "alpha\nmiddle\nomega\n", "left": "one\nmiddle\nomega\n", "right": "alpha\nmiddle\ntwo\n"} {
		inputs[name] = uploadProjectScopeArtifact(t, o.client, o.baseURL, id, "docs", name, "text/markdown", []byte(data))
	}
	raw := o.request("POST", root+"/audits", map[string]any{"profile": map[string]string{"name": "document-review", "version": "1"}, "inputs": inputs, "expectedModelSelectionDigest": preview.Digest}, 201, map[string]string{"Idempotency-Key": "check"})
	var draft auditProgramAudit
	if err := json.Unmarshal(raw, &draft); err != nil {
		t.Fatal(err)
	}
	path := "/v1/audits/" + draft.AuditID
	o.request("POST", path+"/start", nil, 200, map[string]string{"If-Match": fmt.Sprintf("\"%d\"", draft.Revision), "Idempotency-Key": "start"})
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	for {
		var check auditProgramAudit
		if err := auditProgramTryGET(ctx, o.client, o.baseURL+path, &check); err != nil {
			t.Fatal(err)
		}
		if check.State == "completed" && check.SubmittedRunCount == 1 && check.OutstandingRuns == 0 {
			return
		}
		if check.State == "failed" || check.State == "cancelled" {
			t.Fatalf("unexpected check: %+v", check)
		}
		select {
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-tick.C:
		}
	}
}
