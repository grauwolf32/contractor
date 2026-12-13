package hypothesiscyclefollowup_test

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func TestFollowupCallersResolveWithExactDocumentsAndResponseCeiling(t *testing.T) {
	_, source, _, _ := runtime.Caller(0)
	repo := filepath.Clean(filepath.Join(filepath.Dir(source), "../../.."))
	root := t.TempDir()
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs"))); err != nil {
		t.Fatal(err)
	}
	for _, directory := range []string{"workflows", "agent-templates", "instructions", "audit-profiles"} {
		if err := os.CopyFS(filepath.Join(root, directory), os.DirFS(filepath.Join(repo, "configs/evals/hypothesis-cycle-followup", directory))); err != nil {
			t.Fatal(err)
		}
	}
	managed := filepath.Join(t.TempDir(), "managed")
	catalogtest.AddHistory(t, root)
	if _, err := configload.UpdateCatalogLock(root, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	formal, err := snapshot.ResolveAuditProfile(context.Background(), "hypothesis-source-cycle@3")
	if err != nil {
		t.Fatal(err)
	}
	compact, err := snapshot.ResolveAuditProfile(context.Background(), "hypothesis-source-cycle@4")
	if err != nil {
		t.Fatal(err)
	}
	if compact.Workflows["generate"].Stages["generate"].Agents["generator"].Template.Ref.Version != "3" {
		t.Fatal("compact cycle must select the overview generator")
	}
	if !reflect.DeepEqual(compact.Workflows["check"], formal.Workflows["check"]) {
		t.Fatal("compact cycle must preserve the checker and its 16k ceiling")
	}
	smoke, err := snapshot.ResolveAuditProfile(context.Background(), "eval-cycle-followup-smoke@1")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(formal.Workflows, smoke.Workflows) {
		t.Fatal("smoke must exercise exact formal Workflows")
	}
	if formal.Program.Limits.MaxTasks != 12 || smoke.Program.Limits.MaxTasks != 4 {
		t.Fatal("Audit budget drift")
	}
	compactSmoke, err := snapshot.ResolveAuditProfile(context.Background(), "eval-cycle-followup-smoke@2")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(compact.Workflows, compactSmoke.Workflows) || compactSmoke.Program.Limits.MaxTasks != 4 {
		t.Fatal("compact smoke must exercise the formal Workflows within four Tasks")
	}
	checker := formal.Workflows["check"].Stages["check"]
	if checker.ExecutionConfig.Agents["checker"].ModelPolicy.MaxOutputTokens != 16384 {
		t.Fatal("checker response ceiling")
	}
	if _, ok := checker.Context.Artifacts["material"]; !ok {
		t.Fatal("checker lacks exact document input")
	}
	reviewer, err := snapshot.Workflow("eval-cycle-result-review@2")
	if err != nil {
		t.Fatal(err)
	}
	stage := reviewer.Stages["verify"]
	if stage.ExecutionConfig.Agents["writer"].ModelPolicy.MaxOutputTokens != 16384 || stage.Planner.PlannerID != "passthrough" {
		t.Fatal("reviewer budget or execution drift")
	}
	if len(stage.Agents["writer"].Template.Toolsets) != 2 {
		t.Fatal("reviewer must only read evidence and write its report")
	}
}
