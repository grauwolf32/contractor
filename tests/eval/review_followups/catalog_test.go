package reviewfollowups_test

import (
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func TestReviewCallersResolveWithExplicitSkillAndPreservedAuthority(t *testing.T) {
	_, source, _, _ := runtime.Caller(0)
	repo := filepath.Clean(filepath.Join(filepath.Dir(source), "../../.."))
	root := t.TempDir()
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs"))); err != nil {
		t.Fatal(err)
	}
	for _, overlay := range []string{"graph-annotation-consumption", "graph-annotation-consumption-r2", "review-followups"} {
		if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs/evals", overlay))); err != nil {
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
	control, err := snapshot.Workflow("eval-i1-graph@3")
	if err != nil {
		t.Fatal(err)
	}
	candidate, err := snapshot.Workflow("eval-i1-graph@4")
	if err != nil {
		t.Fatal(err)
	}
	left, right := control.Stages["review"], candidate.Stages["review"]
	lc, rc := left.Agents["analyst"], right.Agents["analyst"]
	if len(lc.Template.Skills) != 0 || len(rc.Template.Skills) != 1 || rc.Template.Skills[0].Name != "source-review-evidence" {
		t.Fatal("Only the evidence candidate must select the new packaged Skill")
	}
	if !reflect.DeepEqual(lc.Template.Toolsets, rc.Template.Toolsets) ||
		!reflect.DeepEqual(left.Context, right.Context) ||
		!reflect.DeepEqual(left.Result, right.Result) ||
		!reflect.DeepEqual(left.ExecutionConfig, right.ExecutionConfig) {
		t.Fatal("Evidence guidance changed tool, input, result or model authority")
	}
	if lc.Template.ResponseRecovery != "" || rc.Template.ResponseRecovery != "" {
		t.Fatal("Skill/format successors must not implicitly select response recovery")
	}
	ordinary, err := snapshot.Workflow("source-findings-review@3")
	if err != nil {
		t.Fatal(err)
	}
	previous, err := snapshot.Workflow("source-findings-review@2")
	if err != nil {
		t.Fatal(err)
	}
	newWorker := ordinary.Stages["review"].Agents["reviewer"].Template
	oldWorker := previous.Stages["review"].Agents["reviewer"].Template
	if len(newWorker.Skills) != 1 || newWorker.Skills[0].Name != "source-review-evidence" || len(oldWorker.Skills) != 0 {
		t.Fatal("Ordinary opt-in caller or historical Skill selection drift")
	}
	if !reflect.DeepEqual(newWorker.Toolsets, oldWorker.Toolsets) ||
		!reflect.DeepEqual(ordinary.Stages["review"].ExecutionConfig, previous.Stages["review"].ExecutionConfig) {
		t.Fatal("Ordinary Skill successor changed tools or model selection")
	}
}
