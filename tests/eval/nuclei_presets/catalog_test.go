package nucleipresets_test

import (
	"context"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
)

const packagePin = "sha256:51a3bd4eef14e95bdeb0bad14ca4bd9bd455479a7044b244b76dee8f6dba5014"

func TestPresetClosuresPreserveScannerContracts(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	catalog, _, err := configload.LoadUnionReadOnly(filepath.Join(filepath.Dir(file), "../../../configs"), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	before, err := catalog.Workflow("audit-openapi-nuclei-scan@1")
	if err != nil {
		t.Fatal(err)
	}
	after, err := catalog.Workflow("audit-openapi-nuclei-scan@2")
	if err != nil {
		t.Fatal(err)
	}
	oldStage, stage := before.Stages["scan"], after.Stages["scan"]
	oldAgent, agent := oldStage.Agents["scanner"], stage.Agents["scanner"]
	pin := agent.Template.Execution.Arguments["templates_digest"]
	if pin.Source != "literal" || pin.Value != packagePin || !agent.Template.IsToolWorker() || agent.Template.Execution.TimeoutSeconds != 300 {
		t.Fatal("Missing exact model-free package policy", pin)
	}
	delete(agent.Template.Execution.Arguments, "templates_digest")
	agent.Template.Ref = oldAgent.Template.Ref
	agent.Template.Description = oldAgent.Template.Description
	stage.Agents["scanner"] = agent
	after.Stages["scan"] = stage
	after.Ref = before.Ref
	if !reflect.DeepEqual(before, after) {
		t.Fatal("Non-pin OpenAPI scanner closure changed")
	}
	for _, c := range []struct {
		old, current, ids string
		tasks             int
	}{
		{"openapi-nuclei-scan@1", "openapi-nuclei-response-policy@1", "http-missing-security-headers,weak-csp-detect,csp-script-src-wildcard", 17},
		{"web-scan@1", "web-nuclei-http-methods@1", "http-trace,options-method", 1},
	} {
		t.Run(c.current, func(t *testing.T) {
			old, err := catalog.ResolveAuditProfile(context.Background(), c.old)
			if err != nil {
				t.Fatal(err)
			}
			current, err := catalog.ResolveAuditProfile(context.Background(), c.current)
			if err != nil {
				t.Fatal(err)
			}
			p, q := old.Program, current.Program
			scan, prior := q.Workflows["scan"], p.Workflows["scan"]
			if scan.Parameters["template_ids"] != c.ids || scan.Parameters["tags"] != "" || scan.Parameters["severity"] != "" || q.Limits.MaxTasks != c.tasks || q.Policy.ActiveOperations != "allowed" {
				t.Fatal("Preset selection/scope changed")
			}
			for _, name := range []string{"template_ids", "tags", "severity"} {
				if _, ok := q.Parameters[name]; ok {
					t.Fatal("Override exposed", name)
				}
				if _, ok := scan.ParameterInputs[name]; ok {
					t.Fatal("Filter mapping exposed", name)
				}
				q.Parameters[name] = p.Parameters[name]
				scan.ParameterInputs[name] = prior.ParameterInputs[name]
			}
			if c.tasks == 1 {
				if _, ok := q.Inputs["rulepack"]; ok {
					t.Fatal("Custom rules exposed")
				}
				if _, ok := scan.Inputs["rulepack"]; ok {
					t.Fatal("Custom rules mapped")
				}
				q.Inputs["rulepack"] = p.Inputs["rulepack"]
				scan.Inputs["rulepack"] = prior.Inputs["rulepack"]
				pinned := current.Workflows["scan"].Stages["scan"].Agents["scanner"].Template.Execution.Arguments["templates_digest"]
				if pinned.Source != "literal" || pinned.Value != packagePin {
					t.Fatal("Web package unpinned")
				}
			}
			scan.Parameters["template_ids"] = prior.Parameters["template_ids"]
			scan.Ref = prior.Ref
			q.Workflows["scan"] = scan
			if !reflect.DeepEqual(p, q) {
				t.Fatal("Non-preset Audit contract changed")
			}
		})
	}
}
