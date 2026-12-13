package sourceleads_test

import (
	"context"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func TestSourceLeadsPreserveContracts(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	catalog, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, filepath.Join(filepath.Dir(file), "../../../configs")), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	t.Run("graph", func(t *testing.T) {
		before, err := catalog.ResolveAuditProfile(context.Background(), "source-checklist@7")
		if err != nil {
			t.Fatal(err)
		}
		after, err := catalog.ResolveAuditProfile(context.Background(), "source-checklist-graph@1")
		if err != nil {
			t.Fatal(err)
		}
		binding := after.Program.Workflows["check"]
		binding.Ref = before.Program.Workflows["check"].Ref
		after.Program.Workflows["check"] = binding
		if !reflect.DeepEqual(before.Program, after.Program) {
			t.Fatal("Graph profile changed coverage, limits, passive policy or exact input mappings")
		}
		old := before.Workflows["check"]
		next := after.Workflows["check"]
		prior := old.Stages["check"]
		stage := next.Stages["check"]
		if !strings.HasSuffix(stage.Instructions.Text, prior.Instructions.Text) {
			t.Fatal("Original method replaced")
		}
		for name, agent := range stage.Agents {
			previous := prior.Agents[name].Template
			current := agent.Template
			if current.Ref.Version != "7" || current.Instructions != stage.Instructions {
				t.Fatal("Wrong graph successor")
			}
			n := 0
			current.Toolsets = slices.DeleteFunc(append([]contracts.ToolsetSelection(nil), current.Toolsets...), func(s contracts.ToolsetSelection) bool {
				if s.Ref.ToolsetID != "code-analysis" {
					return false
				}
				n++
				if s.Ref.Version != "1" || !reflect.DeepEqual(s.Tools, []string{"entrypoint_paths_to", "find_callees", "find_callers", "find_symbol", "graph_summary", "paths_between"}) {
					t.Fatal("Unexpected graph capability")
				}
				return true
			})
			if n != 1 {
				t.Fatal("Missing graph selection")
			}
			current.Ref = previous.Ref
			current.Instructions = previous.Instructions
			if !reflect.DeepEqual(previous, current) {
				t.Fatal("Other checker capability or Skill changed")
			}
			agent.Template = current
			stage.Agents[name] = agent
		}
		stage.Instructions = prior.Instructions
		next.Stages["check"] = stage
		next.Ref = old.Ref
		if !reflect.DeepEqual(old, next) {
			t.Fatal("Graph budget, workspace, document or result contract changed")
		}
	})
	t.Run("one-scan-review", func(t *testing.T) {
		before, err := catalog.Workflow("source-findings-review@3")
		if err != nil {
			t.Fatal(err)
		}
		after, err := catalog.Workflow("semgrep-source-review@1")
		if err != nil {
			t.Fatal(err)
		}
		scanner, err := catalog.Workflow("semgrep-scan@1")
		if err != nil {
			t.Fatal(err)
		}
		scan := after.Stages["scan"]
		originalScan := scanner.Stages["scan"]
		if scan.On.Succeeded.NextStage != "review" {
			t.Fatal("Scanner does not hand off to review")
		}
		scan.On = originalScan.On
		scan.WorkflowOutputs = originalScan.WorkflowOutputs
		if !reflect.DeepEqual(scan, originalScan) {
			t.Fatal("Scanner implementation, model absence, limits or exact source/rulepack bindings changed")
		}
		prior := before.Stages["review"]
		stage := after.Stages["review"]
		if !strings.HasSuffix(stage.Instructions.Text, prior.Instructions.Text) {
			t.Fatal("Review method replaced")
		}
		selected, ok := stage.Context.Artifacts["scan_report"]
		if !ok || !selected.Required || selected.Namespace != "scanner" || selected.Name != "report" {
			t.Fatal("Report handoff is not exact")
		}
		for _, slot := range []string{"scan_report", "material", "materials"} {
			delete(stage.Context.Artifacts, slot)
		}
		for name, agent := range stage.Agents {
			previous := prior.Agents[name].Template
			current := agent.Template
			n := 0
			current.Toolsets = slices.DeleteFunc(append([]contracts.ToolsetSelection(nil), current.Toolsets...), func(s contracts.ToolsetSelection) bool {
				if s.Ref.ToolsetID != "run-artifacts" {
					return false
				}
				n++
				if s.Ref.Version != "1" || !reflect.DeepEqual(s.Tools, []string{"read_artifact"}) {
					t.Fatal("Too much reader authority")
				}
				return true
			})
			if n != 1 || current.Ref.Version != "6" || current.Instructions != stage.Instructions {
				t.Fatal("Wrong reviewer successor")
			}
			current.Ref = previous.Ref
			current.Instructions = previous.Instructions
			if !reflect.DeepEqual(previous, current) {
				t.Fatal("Original reviewer contract changed")
			}
			agent.Template = current
			stage.Agents[name] = agent
			selection := stage.ExecutionConfig.Agents[name]
			selection.Origins = prior.ExecutionConfig.Agents[name].Origins
			stage.ExecutionConfig.Agents[name] = selection
		}
		stage.Instructions = prior.Instructions
		if stage.On.Summarized != nil && prior.On.Summarized != nil {
			effective := stage.On.Summarized.Escalate.ExecutionConfig.Effective
			for name, selection := range effective.Agents {
				selection.Origins = prior.On.Summarized.Escalate.ExecutionConfig.Effective.Agents[name].Origins
				effective.Agents[name] = selection
			}
			stage.On.Summarized.Escalate.ExecutionConfig.Effective = effective
		}
		if !reflect.DeepEqual(prior, stage) {
			t.Fatal("Effective review model, budget, publication, summarizer, completion or scope changed")
		}
		if len(after.Stages) != 2 || after.EntryStage != "scan" || len(after.Outputs) != 2 || !after.Outputs["scan_report"].Required {
			t.Fatal("Unexpected stage/output contract")
		}
		if !reflect.DeepEqual(before.Inputs["source"], after.Inputs["source"]) || !reflect.DeepEqual(before.Outputs["report"], after.Outputs["report"]) {
			t.Fatal("Ordinary review input/output contract changed")
		}
	})
}
