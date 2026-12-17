//go:build e2e

package e2e

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/jackc/pgx/v5/pgxpool"
)

// This test owns a newly created database including its restore target.
// Never run PostgreSQL utilities against the supplied parent database.
func TestModelCapacityOfflineTransfer(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Minute)
	defer cancel()
	url := isolatedDatabase(t, ctx, os.Getenv("CONTRACTOR_TEST_DATABASE_URL"))
	temp := t.TempDir()
	root := stageE2EConfiguration(t, filepath.Join(repoRoot(t), "configs", "e2e"), filepath.Join(temp, "configs"), "http://127.0.0.1:9999/v1")
	stageCapacityCatalog(t, root)
	binary := sharedServerBinary(t)
	path := filepath.Join(temp, "allocation.json")
	migrate := func(plan *settingsstore.ModelAllocation, want string) {
		t.Helper()
		args := []string{"migrate", "--operator-config-root", root}
		if plan != nil {
			b, e := json.Marshal(plan)
			if e != nil {
				t.Fatal(e)
			}
			if e = os.WriteFile(path, b, 0600); e != nil {
				t.Fatal(e)
			}
			args = append(args, "--model-allocation", path)
		}
		c := exec.CommandContext(ctx, binary, args...)
		c.Env = []string{"CONTRACTOR_DATABASE_URL=" + url}
		b, e := c.CombinedOutput()
		if (e == nil) != (want == "") || !strings.Contains(string(b), want) {
			t.Fatalf("migrate: %v %s", e, b)
		}
		if want == "" {
			t.Logf("%s", b)
		}
	}
	manager := func() (*config.Snapshot, settingsstore.ModelInventory) {
		snapshot, _, err := configload.LoadUnionReadOnly(root, filepath.Join(temp, "managed-configs"))
		if err != nil {
			t.Fatal(err)
		}
		target, err := config.ReadOfflineModels(root, snapshot)
		if err != nil {
			t.Fatal(err)
		}
		return snapshot, target.Inventory
	}
	snapshot, inv := manager()
	migrate(&settingsstore.ModelAllocation{ExpectedRevision: "1", CatalogDigest: inv.Digest, ModelLimits: inv.Defaults}, "initialized database")
	migrate(nil, "")
	pool, err := pgxpool.New(ctx, url)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	store := settingsstore.NewPostgresStore(pool)
	if err := store.BindSchedulerCatalog(ctx, settingsstore.CatalogFreeDigest, settingsstore.ModelLimits{"*": 1}); err != nil {
		t.Fatal(err)
	}
	if err = store.BindSchedulerCatalog(ctx, inv.Digest, inv.Defaults); err == nil {
		t.Fatal("missing allocation")
	}
	plan := settingsstore.ModelAllocation{ExpectedRevision: "1", CatalogDigest: inv.Digest, ModelLimits: settingsstore.ModelLimits{"fixture-a": 1}}
	migrate(&plan, "invalid")
	plan.ModelLimits["fixture-b"] = 4
	migrate(&plan, "")
	migrate(&plan, "")
	check := func(revision uint64, digest string) {
		t.Helper()
		v, err := store.GetSchedulerSettings(ctx)
		if err != nil || v.Revision != revision || v.CatalogDigest != digest || !maps.Equal(v.ModelLimits, plan.ModelLimits) || v.MaxConcurrentToolRuns != 2 {
			t.Fatal(v, err)
		}
	}
	check(2, inv.Digest)
	if _, err = store.InitializeModelSelection(ctx, settingsstore.ModelSelectionValue{DefaultModel: "fixture-a", Roles: map[string]string{}}); err != nil {
		t.Fatal(err)
	}
	projects := projectstore.NewPostgresStore(pool)
	project, _, err := projects.Create(ctx, projectstore.CreateParams{OwnerID: "owner", ProjectID: "project-offline", Name: "Preserve", Kind: projectstore.KindProject, IdempotencyKey: "offline", RequestDigest: contentdigest.Bytes([]byte("create"))})
	if err != nil {
		t.Fatal(err)
	}
	missing := "removed-profile"
	if _, err = projects.Update(ctx, projectstore.UpdateParams{ProjectID: project.ProjectID, OwnerID: project.OwnerID, Name: project.Name, ExpectedRevision: 1, ModelID: &missing, SetModel: true}); err != nil {
		t.Fatal(err)
	}
	w, err := snapshot.Workflow("fixture-mixed@1")
	if err != nil {
		t.Fatal(err)
	}
	data, err := resolved.EncodeResolvedWorkflowSnapshot(w)
	if err != nil {
		t.Fatal(err)
	}
	runs := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	terminal := func(id string) {
		if _, err := runs.TransitionRun(ctx, id, runstore.RunInitializing, runstore.RunFailed, runstore.Reason{Code: "test_complete"}); err != nil {
			t.Fatal(err)
		}
	}
	for i := range 257 {
		id := fmt.Sprintf("transfer-%03d", i)
		if _, err = runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{OwnerID: "owner", RunID: id, WorkflowName: w.Ref.Name, WorkflowVersion: w.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: data, LaneClass: resolved.EntryLaneClass(w), RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()}); err != nil {
			t.Fatal(err)
		}
		if i != 0 {
			terminal(id)
		}
	}
	const active = "transfer-000"
	retained, err := runs.GetRun(ctx, active)
	if err != nil {
		t.Fatal(err)
	}
	// Retrying the committed transfer accepts the one compatible active pin
	// while skipping all terminal history.
	migrate(&plan, "")
	backup := filepath.Join(temp, "backup.dump")
	pg := func(name string, args ...string) {
		t.Helper()
		v := pool.Config().ConnConfig
		c := exec.CommandContext(ctx, name, args...)
		c.Env = []string{"PGDATABASE=" + v.Database, "PGUSER=" + v.User, "PGHOST=" + v.Host, "PGPORT=" + strconv.Itoa(int(v.Port)), "PGPASSWORD=" + v.Password}
		if err := c.Run(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
	}
	pg("pg_dump", "--format=custom", "--no-owner", "--file", backup)
	pg("pg_restore", "--list", backup)
	// Replace a route under a new inventory identity in the private target.
	files, err := filepath.Glob(filepath.Join(root, "model-policies", "*_fixture_b.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range append(files, filepath.Join(root, "model-selection.json")) {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		changed := strings.ReplaceAll(string(b), strings.Repeat("b", 16), strings.Repeat("c", 16))
		if err = os.WriteFile(f, []byte(changed), 0600); err != nil {
			t.Fatal(err)
		}
	}
	_, target := manager()
	plan.ExpectedRevision = "2"
	migrate(&plan, "invalid")
	plan.CatalogDigest = target.Digest
	migrate(&plan, "required Run model dependencies")
	check(2, inv.Digest)
	terminal(active)
	migrate(&plan, "")
	check(3, target.Digest)
	if err = store.BindSchedulerCatalog(ctx, target.Digest, target.Defaults); err != nil {
		t.Fatal(err)
	}
	after, err := runs.GetRun(ctx, active)
	if err != nil || string(retained.WorkflowSnapshot) != string(after.WorkflowSnapshot) {
		t.Fatal("rewritten snapshot", err)
	}
	// Restore only our own isolated database and re-read the original state.
	pool.Reset()
	pg("pg_restore", "--dbname", pool.Config().ConnConfig.Database, "--single-transaction", "--clean", "--if-exists", "--no-owner", backup)
	check(2, inv.Digest)
	restored, err := runs.GetRun(ctx, active)
	if err != nil || string(restored.WorkflowSnapshot) != string(retained.WorkflowSnapshot) || restored.State != retained.State {
		t.Fatal("restored snapshot", err)
	}
}
