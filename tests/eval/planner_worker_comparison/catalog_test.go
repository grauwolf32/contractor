package plannerworkercomparison_test

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/configload"
)

func comparisonCatalog(t *testing.T) *config.Snapshot {
	t.Helper()
	_, source, _, _ := runtime.Caller(0)
	root := filepath.Clean(filepath.Join(filepath.Dir(source), "../../.."))
	catalog := t.TempDir()
	if err := os.CopyFS(catalog, os.DirFS(filepath.Join(root, "configs"))); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(catalog, os.DirFS(filepath.Join(filepath.Dir(source), "catalog"))); err != nil {
		t.Fatal(err)
	}
	// The historical comparison and its preparation locks are evidence.
	// Stage private test identities for the three affected revisions. Their
	// old selectors must never resolve to different content.
	for _, arm := range []string{"streamline-summary", "passthrough-compaction"} {
		old := "planner-worker-eval-" + arm
		for _, v := range []string{"4", "5", "6"} {
			for _, kind := range []string{"agent-templates", "workflows"} {
				path := filepath.Join(catalog, kind, old+"-v"+v+".yaml")
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				text := strings.Replace(string(data), "name: "+old+"\n", "name: recovery-fixture-"+arm+"\n", 1)
				if kind == "agent-templates" {
					const option = "  responseRecovery: document@1\n"
					if strings.Count(text, option) != 1 {
						t.Fatal("historical template drift")
					}
					text = strings.Replace(text, option, "", 1)
				} else {
					text = strings.Replace(text, "template: "+old+"@"+v, "template: recovery-fixture-"+arm+"@"+v, 1)
				}
				if err := os.WriteFile(path, []byte(text), 0600); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	managed := filepath.Join(t.TempDir(), "managed")
	if _, err := configload.UpdateCatalogLock(catalog, managed); err != nil {
		t.Fatal(err)
	}
	snapshot, _, err := configload.LoadUnionReadOnly(catalog, managed)
	if err != nil {
		t.Fatal(err)
	}
	return snapshot
}

func TestOrdinaryCompositionsResolveWithSameWorkerContract(t *testing.T) {
	_, source, _, _ := runtime.Caller(0)
	snapshot := comparisonCatalog(t)
	a, err := snapshot.Workflow("recovery-fixture-streamline-summary@6")
	if err != nil {
		t.Fatal(err)
	}
	b, err := snapshot.Workflow("recovery-fixture-passthrough-compaction@6")
	if err != nil {
		t.Fatal(err)
	}
	left, right := a.Stages["analyze"], b.Stages["analyze"]
	if len(a.Stages) != 1 || len(b.Stages) != 1 || a.StageTimeoutSeconds != 3600 || b.StageTimeoutSeconds != 3600 {
		t.Fatal("Both arms must have one bounded60minute Stage without extra attempts")
	}
	if left.Planner.Selector() != "streamline@1" || right.Planner.Selector() != "passthrough@1" {
		t.Fatal("Planner treatment differs from the requested comparison")
	}
	if left.PlannerContextManagement != nil || right.PlannerContextManagement != nil {
		t.Fatal("Independent Planner compaction must remain disabled")
	}
	lw, rw := left.Agents["builder"], right.Agents["builder"]
	if lw.Template.Summarizer == nil || lw.ContextManagement.IsCompact() || rw.Template.Summarizer != nil || !rw.ContextManagement.IsCompact() {
		t.Fatal("Expected terminal summary versus native Worker compaction")
	}
	if !reflect.DeepEqual(lw.Template.Toolsets, rw.Template.Toolsets) ||
		!reflect.DeepEqual(lw.Template.Instructions, rw.Template.Instructions) || lw.Namespace != rw.Namespace ||
		!reflect.DeepEqual(left.Result, right.Result) || !reflect.DeepEqual(left.Context, right.Context) {
		t.Fatal("Shared Worker capability/input/result authority differs")
	}
	if lw.Template.Summarizer.ContextWindowRatio != 0.175 {
		t.Fatal("Terminal summary boundary must use the unchanged1Mwindow at ratio0.175")
	}
	if rw.ContextManagement.ContextWindowRatio != 0.175 {
		t.Fatal("Native compaction must use the same175kcontext boundary")
	}
	if !reflect.DeepEqual(left.Result.Artifacts["progress"].MediaTypes, []string{"application/json", "text/plain"}) && !reflect.DeepEqual(left.Result.Artifacts["progress"].MediaTypes, []string{"text/plain", "application/json"}) {
		t.Fatal("Both supported ledger representations must be accepted")
	}
	lc, rc := left.ExecutionConfig.Agents["builder"], right.ExecutionConfig.Agents["builder"]
	if !reflect.DeepEqual(lc.ModelPolicy, rc.ModelPolicy) || lc.SummarizerModelPolicy == nil || lc.CompactorModelPolicy != nil || rc.SummarizerModelPolicy != nil || rc.CompactorModelPolicy == nil {
		t.Fatal("Model/policy role closure is not the intended treatment")
	}
	if left.ExecutionConfig.Planner == nil || right.ExecutionConfig.Planner != nil {
		t.Fatal("Passthrough must not acquire a model-backed Planner")
	}
	if left.ExecutionConfig.Planner.ModelPolicy.MaxOutputTokens != 24576 || lc.SummarizerModelPolicy.MaxOutputTokens != 24576 || rc.CompactorModelPolicy.MaxOutputTokens != 56000 {
		t.Fatal("User output floor must raise Planner and summarizer without lowering compactor")
	}
	old, err := snapshot.Workflow("recovery-fixture-streamline-summary@4")
	if err != nil {
		t.Fatal(err)
	}
	oldStage := old.Stages["analyze"]
	if oldStage.ExecutionConfig.Planner.ModelPolicy.MaxOutputTokens != 16384 || oldStage.ExecutionConfig.Agents["builder"].SummarizerModelPolicy.MaxOutputTokens != 8192 {
		t.Fatal("Published old policies must retain their exact output limits")
	}
	oldPlanner, newPlanner := oldStage.ExecutionConfig.Planner.ModelPolicy, left.ExecutionConfig.Planner.ModelPolicy
	oldSummary, newSummary := *oldStage.ExecutionConfig.Agents["builder"].SummarizerModelPolicy, *lc.SummarizerModelPolicy
	oldPlanner.MaxOutputTokens, oldSummary.MaxOutputTokens = 24576, 24576
	oldPlanner.Ref = newPlanner.Ref
	oldSummary.Ref = newSummary.Ref
	if !reflect.DeepEqual(oldPlanner, newPlanner) || !reflect.DeepEqual(oldSummary, newSummary) {
		t.Fatal("Output budget successor changed another model/policy setting")
	}
	policy := lc.ModelPolicy
	if policy.ContextWindowTokens != 1000000 || policy.MaxOutputTokens != 32768 || policy.MaxTotalTokens != 5000000 || policy.MaxModelCalls != 64 || policy.MaxToolCalls != 128 {
		t.Fatal("Only the bounded test-owned cumulative budget may change")
	}
	for _, history := range []string{"history/preparation.lock-v1.json", "history/preparation.lock-v2.json", "history/preparation.lock-v3.json", "history/preparation.lock-v4.json", "history/preparation.lock-v5.json", "history/preparation.lock-v6.json", "history/preparation.lock-v7.json"} {
		oldLock, err := os.ReadFile(filepath.Join(filepath.Dir(source), history))
		if err != nil {
			t.Fatal(err)
		}
		var historical struct {
			Files map[string]string `json:"files"`
		}
		if err := json.Unmarshal(oldLock, &historical); err != nil {
			t.Fatal(err)
		}
		for name, expected := range historical.Files {
			if !filepath.IsLocal(name) || len(name) < 8 || name[:8] != "catalog/" {
				continue
			}
			raw, err := os.ReadFile(filepath.Join(filepath.Dir(source), name))
			if err != nil || fmt.Sprintf("sha256:%x", sha256.Sum256(raw)) != expected {
				t.Fatalf("Historical published identity changed: %s", name)
			}
		}
	}
}
