package workflowimprovements_test

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
)

func jsonValue(t *testing.T, value any) any {
	t.Helper()
	raw, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	var result any
	if err = json.Unmarshal(raw, &result); err != nil {
		t.Fatal(err)
	}
	return result
}

// Only a complete current-model policy or its inherited auxiliary source can
// differ. Auxiliary spending limits, transport, tools and every other field
// remain compared, including late Planner escalation paths.
func normalizeModel(t *testing.T, before, after any, key, path string, expected map[string]any) any {
	t.Helper()
	b, bok := before.(map[string]any)
	a, aok := after.(map[string]any)
	if bok && aok {
		if key == "modelPolicy" || key == "modelSource" {
			ref, _ := b["ref"].(map[string]any)
			role, _ := ref["policyId"].(string)
			if want, ok := expected[role]; ok {
				if !reflect.DeepEqual(after, want) {
					t.Fatalf("Wrong complete configured policy at %s", path)
				}
				return before
			}
		}
		if len(b) != len(a) {
			t.Fatalf("Unexpected keys at %s: %v vs %v", path, keys(b), keys(a))
		}
		for k, v := range b {
			other, ok := a[k]
			if !ok {
				t.Fatalf("Missing field %s/%s", path, k)
			}
			a[k] = normalizeModel(t, v, other, k, path+"/"+k, expected)
		}
		return a
	}
	bs, bsok := before.([]any)
	as, asok := after.([]any)
	if bsok && asok {
		if len(bs) != len(as) {
			t.Fatalf("Collection changed at %s", path)
		}
		for i, v := range bs {
			as[i] = normalizeModel(t, v, as[i], key, fmt.Sprintf("%s/%d", path, i), expected)
		}
		return as
	}
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("Non-model contract changed at %s", path)
	}
	return after
}
func keys(m map[string]any) []string {
	result := []string{}
	for k := range m {
		result = append(result, k)
	}
	return result
}

func TestEvalAliasesPreserveCompleteContracts(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	repo := filepath.Join(filepath.Dir(file), "../../..")
	root := filepath.Join(t.TempDir(), "configs")
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs"))); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(root, os.DirFS(filepath.Join(repo, "configs/evals/workflow-improvements"))); err != nil {
		t.Fatal(err)
	}
	managed := filepath.Join(t.TempDir(), "managed")
	if _, err := configload.UpdateCatalogLock(root, managed); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, managed)
	if err != nil {
		t.Fatal(err)
	}
	expected := map[string]any{}
	for _, role := range []string{"worker", "planner"} {
		policy, err := catalog.ModelPolicy(role + "_qwen4_orcarouter_5b575331d2f5ddf4@1")
		if err != nil {
			t.Fatal(err)
		}
		wantOutput := 32768
		if role == "planner" {
			wantOutput = 16384
		}
		if policy.MaxOutputTokens != wantOutput || policy.ContextWindowTokens != 262144 {
			t.Fatal("Wrong configured Qwen capacity")
		}
		expected[role] = jsonValue(t, policy)
	}
	for _, c := range []struct{ baseline, alias, compat string }{
		{"source-findings-review@3", "eval-source-scan-control@1", "source"},
		{"semgrep-source-review@1", "eval-source-scan-candidate@1", ""},
		{"vulnerability-chaining@1", "eval-http-discovery-control@1", "http"},
		{"web-discovery-review@1", "eval-http-discovery-candidate@1", ""},
	} {
		t.Run(c.alias, func(t *testing.T) {
			old, err := catalog.Workflow(c.baseline)
			if err != nil {
				t.Fatal(err)
			}
			current, err := catalog.Workflow(c.alias)
			if err != nil {
				t.Fatal(err)
			}
			before := jsonValue(t, old).(map[string]any)
			after := jsonValue(t, current).(map[string]any)
			after["ref"] = before["ref"]
			inputs := after["inputs"].(map[string]any)
			if c.compat != "" {
				slot := "rulepack"
				if c.compat == "http" {
					slot = "wordlist"
				}
				contract, ok := inputs[slot].(map[string]any)
				if !ok || contract["required"] != false {
					t.Fatal("Compatibility input must be optional")
				}
				delete(inputs, slot)
				// The control accepts exact case bytes but does not insert scanner leads
				// or a new context binding; the full comparison below enforces this.
				if c.compat == "http" {
					params := after["parameters"].(map[string]any)
					if params["target"].(map[string]any)["required"] != false {
						t.Fatal("Target compatibility must be optional")
					}
					delete(params, "target")
				}
			}
			normalized := normalizeModel(t, before, after, "", "workflow", expected)
			if !reflect.DeepEqual(before, normalized) {
				t.Fatal("Alias changed non-model behavior")
			}
		})
	}
	for _, arm := range []string{"control", "candidate"} {
		t.Run("audit/"+arm, func(t *testing.T) {
			before, err := catalog.AuditProfile("web-discovery-review@1")
			if err != nil {
				t.Fatal(err)
			}
			after, err := catalog.AuditProfile("eval-http-discovery-" + arm + "@1")
			if err != nil {
				t.Fatal(err)
			}
			binding := after.Program.Workflows["review"]
			if binding.Ref != "eval-http-discovery-"+arm+"@1" {
				t.Fatal("Wrong exact Workflow caller")
			}
			binding.Ref = before.Program.Workflows["review"].Ref
			after.Program.Workflows["review"] = binding
			if !reflect.DeepEqual(jsonValue(t, before.Program), jsonValue(t, after.Program)) {
				t.Fatal("Audit wrapper changed the task, bounds, authority or material bindings")
			}
		})
	}

}
