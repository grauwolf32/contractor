package config

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func TestSharedWorkflowCallPublishedClosure(t *testing.T) {
	root := copyCoreFixture(t)
	for _, name := range []string{"order-copy.yaml", "order-read.yaml"} {
		writeFile(t, filepath.Join(root, "workflows", name), readFile(t, "testdata/workflow-call/"+name))
	}
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	var fixture struct{ Workflow string }
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-call.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	source := fixture.Workflow
	if source != string(readFile(t, "testdata/workflow-call/caller.yaml")) {
		t.Fatal("workflow-call fixture differs from the Scheduler and process catalog")
	}
	candidate, err := catalog.prepareWorkflowDocument(source)
	if err != nil {
		t.Fatal(err)
	}
	w := candidate.workflow.Clone()
	g := w.Stages["r1_check"].ActionGate
	if g == nil || len(g.Choices) != 2 || len(w.Stages) != 15 {
		t.Fatalf("invalid call closure: %v stages %d", g, len(w.Stages))
	}
	for _, target := range g.Choices {
		child, err := catalog.Workflow(target.Workflow)
		if err != nil {
			t.Fatal(err)
		}
		want, err := contentdigest.JSON(child)
		if err != nil || target.Digest != want {
			t.Fatalf("pin mismatch: %v", err)
		}
	}
	raw, err := resolved.EncodeResolvedWorkflowSnapshot(w)
	if err != nil {
		t.Fatal(err)
	}
	restored, err := resolved.DecodeResolvedWorkflowSnapshot(raw)
	if err != nil {
		t.Fatal(err)
	}
	delete(g.Choices, "second")
	if len(candidate.workflow.Stages["r1_check"].ActionGate.Choices) != 2 {
		t.Fatal("escaped action aliases")
	}
	for _, name := range []string{"r1_check", "r2_check"} {
		stage := restored.Stages[name]
		for alias, target := range stage.ActionGate.Choices {
			next, err := stage.SelectNext([]byte(fmt.Sprintf(`{"kind":"go","action":%q}`, alias)))
			if err != nil || next != target.NextStage {
				t.Fatalf("target %q: %v", next, err)
			}
		}
	}
	for name, mutate := range map[string]func(*resolved.ActionGate){
		"missing-target": func(g *resolved.ActionGate) {
			target := g.Choices["second"]
			target.NextStage = "unknown"
			g.Choices["second"] = target
		},
		"colliding-target": func(g *resolved.ActionGate) { g.Choices["first"] = g.Choices["second"] },
		"cycle": func(g *resolved.ActionGate) {
			target := g.Choices["second"]
			target.NextStage = "r1_check"
			g.Choices["second"] = target
		},
		"digest": func(g *resolved.ActionGate) {
			target := g.Choices["second"]
			target.Digest = "bad"
			g.Choices["second"] = target
		},
	} {
		t.Run(name, func(t *testing.T) {
			tampered := restored.Clone()
			mutate(tampered.Stages["r1_check"].ActionGate)
			raw, err := resolved.EncodeResolvedWorkflowSnapshot(tampered)
			if err == nil {
				_, err = resolved.DecodeResolvedWorkflowSnapshot(raw)
			}
			if err == nil {
				t.Fatal("accepted invalid stored action table")
			}
		})
	}
	for _, tc := range []struct{ name, old, next string }{
		{"recursive", "order-copy@1", "bounded-call@1"},
		{"unavailable", "order-copy@1", "order-copy@2"},
		{"floating", "order-copy@1", "order-copy"},
		{"duplicate", "second:", "first:"},
		{"mixed", "call:", "planner: single@1\n      call:"},
		{"alias", "source: {namespace: check", "unknown: {namespace: check"},
		{"hidden", "namespace: check, name: copied, required", "namespace: other, name: copied, required"},
		{"missing-result", "artifact: copied", "artifact: missing"},
		{"field-conflict", "field: action", "field: kind"},
		{"wrong-media", "mediaTypes: [application/json]\n            from: {namespace: selected", "mediaTypes: [text/plain]\n            from: {namespace: selected"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := strings.Replace(source, tc.old, tc.next, 1)
			if bad == source {
				t.Fatal("mutation did not apply")
			}
			if _, err := catalog.prepareWorkflowDocument(bad); err == nil {
				t.Fatal("accepted invalid call")
			}
		})
	}
	for n := 8; n <= 9; n++ {
		choices := ""
		for i := 0; i < n; i++ {
			choices += fmt.Sprintf("    action%d: {workflow: order-read@1}\n", i)
		}
		many := source[:strings.Index(source, "    first:")] + choices + source[strings.Index(source, "  entryStage:"):]
		_, err := catalog.prepareWorkflowDocument(many)
		if (err == nil) != (n == 8) {
			t.Errorf("choices=%d, err=%v", n, err)
		}
	}
}

func TestResearchNextPinnedChoices(t *testing.T) {
	root := copyCoreFixture(t)
	for _, name := range []string{"order-copy.yaml", "order-read.yaml"} {
		writeFile(t, filepath.Join(root, "workflows", name), readFile(t, "testdata/workflow-call/"+name))
	}
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	source := string(readFile(t, "testdata/workflow-call/research-next.yaml"))
	good, err := catalog.prepareWorkflowDocument(source)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range [][2]string{
		{"kind: explore", "kind: other"},
		{"kind: falsify", "kind: ''"},
		{"adaptive@1", "learned@1"},
		{"adaptive@1", "epsilon-greedy@1"},
		{"source: literal, value: adaptive@1", "source: parameter, name: strategy"},
		{"strategy:", "seed: {source: literal, value: '00'}\n          strategy:"},
		{"strategy:", "cutoff: {source: literal, value: '1'}\n          strategy:"},
		{"strategy:", "mode: {source: literal, value: finish}\n          strategy:"},
		{"field: action", "field: target"},
		{"field: kind", "field: reason"},
	} {
		changed := strings.Replace(source, tc[0], tc[1], 1)
		if _, err := catalog.prepareWorkflowDocument(changed); changed == source || err == nil {
			t.Errorf("accepted %v", tc)
		}
	}
	// Both terminal outputs are exact copies of internal control data.
	marked := strings.Replace(source, "result: {required: true,", "result: {required: true, projectMaterial: true,", 1)
	if _, err := catalog.prepareWorkflowDocument(marked); err == nil || !strings.Contains(err.Error(), "projectMaterial") {
		t.Fatalf("copied action decision should remain private: %v", err)
	}
	w := good.workflow.Clone()
	g := w.Stages["r1_check"].ActionGate
	x := g.Choices["second"]
	x.Tokens = 1
	g.Choices["second"] = x
	raw, err := resolved.EncodeResolvedWorkflowSnapshot(w)
	if err == nil {
		_, err = resolved.DecodeResolvedWorkflowSnapshot(raw)
	}
	if err == nil {
		t.Fatal("accepted a price unrelated to the selected Workflow")
	}
}

func TestSharedResearchUpdateWorkflow(t *testing.T) {
	root := copyCoreFixture(t)
	for _, name := range []string{"research-propose.yaml", "research-read.yaml"} {
		writeFile(t, filepath.Join(root, "workflows", name), readFile(t, "testdata/workflow-call/"+name))
	}
	writeFile(t, filepath.Join(root, "agent-templates", "research_producer.yaml"), readFile(t, "../../tests/e2e/testdata/research-cycle/producer.yaml"))
	writeFile(t, filepath.Join(root, "instructions", "research-fixture.md"), []byte("Return the chosen observation."))
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	var fixture struct{ Workflow string }
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "research-decision.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	gated := fixture.Workflow
	if gated != string(readFile(t, "testdata/workflow-call/research-decision.yaml")) {
		t.Fatal("evidence fixture differs from the process catalog")
	}
	decision, err := catalog.prepareWorkflowDocument(gated)
	if err != nil {
		t.Fatal(err)
	}
	snapshot, err := resolved.EncodeResolvedWorkflowSnapshot(*decision.workflow)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = resolved.DecodeResolvedWorkflowSnapshot(snapshot); err != nil {
		t.Fatal(err)
	}
	for _, pair := range [][2]string{{"q0=g0", "q0=g1"}, {"q0=g0", "q1=g0"}, {"coverage@1", "coverage@2"}, {"sha256:1618", "sha256:1619"}, {"q0=g0,q1=g0", "q1=g0,q0=g0"}, {"mode: {source: literal, value: finish}", "mode: {source: literal, value: choose}"}} {
		if _, err := catalog.prepareWorkflowDocument(strings.Replace(gated, pair[0], pair[1], 1)); err == nil {
			t.Fatalf("accepted %v", pair)
		}
	}
	// Matching exits still need independently valid pins. Studio only checks
	// that the bindings are present and agree.
	for _, pair := range [][2]string{
		{"q0=g0", "q0="}, {"q0=g0", "q1=g0"}, {"q0=g0", "q0=g1"},
		{"q0=g0,q1=g0,q2=g1,q3=g1,q4=g2,q5=g2,q6=g3,q7=g3", "custom=source"},
		{"coverage@1", "coverage@2"}, {"sha256:1618", "sha256:1619"},
	} {
		if strings.Count(gated, pair[0]) != 2 {
			t.Fatalf("expected both exits for %s", pair[0])
		}
		if _, err := catalog.prepareWorkflowDocument(strings.ReplaceAll(gated, pair[0], pair[1])); err == nil {
			t.Fatalf("accepted invalid matching pins %v", pair)
		}
	}
	source := string(readFile(t, "testdata/workflow-call/research-update.yaml"))
	good, err := catalog.prepareWorkflowDocument(source)
	if err != nil {
		t.Fatal(err)
	}
	t.Run("feedback", func(t *testing.T) {
		const marker = "call: {selector:"
		sourceWith := func(v string) string {
			return strings.Replace(source, marker, "call: {checkWorkerResults: "+v+", selector:", 1)
		}
		for _, raw := range []string{"false", "null", `"true"`, "1", "[]"} {
			if _, err := catalog.prepareWorkflowDocument(sourceWith(raw)); err == nil {
				t.Fatalf("accepted %s", raw)
			}
		}
		checked, err := catalog.prepareWorkflowDocument(sourceWith("true"))
		if err != nil {
			t.Fatal(err)
		}
		raw, err := resolved.EncodeResolvedWorkflowSnapshot(*checked.workflow)
		if err != nil {
			t.Fatal(err)
		}
		w, err := resolved.DecodeResolvedWorkflowSnapshot(raw)
		if err != nil {
			t.Fatal(err)
		}
		marked := 0
		for k, stage := range w.Stages {
			old := good.workflow.Stages[k]
			if old.CheckBeforeNext || old.ChecksWorkerResults() {
				t.Fatalf("control changed: %s", k)
			}
			want := strings.HasSuffix(k, "_verify")
			if stage.CheckBeforeNext != want || stage.ChecksWorkerResults() != want {
				t.Fatalf("unexpected check selection %s", k)
			}
			if !want {
				continue
			}
			marked++
			slot := resolved.NewWorkerResultRequirements(stage, w.Outputs).Slots()["copied"]
			if !slot.Required || slot.From.Namespace != strings.TrimSuffix(k, "verify")+"producer" || !slices.Equal(slot.MediaTypes, []string{"application/json"}) {
				t.Fatalf("wrong grant %s: %+v", k, slot)
			}
		}
		if marked != 32 {
			t.Fatalf("checked %d branches", marked)
		}
		child, err := catalog.Workflow("research-propose@1")
		if err != nil || !child.Stages["verify"].ChecksWorkerResults() || child.Stages["verify"].CheckBeforeNext {
			t.Fatalf("changed child: %v", err)
		}
		for _, tc := range []string{"missing-reader", "partial", "stray"} {
			tampered := w.Clone()
			const name = "r2_execute_c1_verify"
			x := tampered.Stages[name]
			switch tc {
			case "missing-reader":
				x.Result.Artifacts["copied"].From.Name = "other"
			case "partial":
				x.CheckBeforeNext = false
			case "stray":
				y := tampered.Stages["r2_update"]
				y.CheckBeforeNext = true
				tampered.Stages["r2_update"] = y
			}
			tampered.Stages[name] = x
			raw, err = resolved.EncodeResolvedWorkflowSnapshot(tampered)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = resolved.DecodeResolvedWorkflowSnapshot(raw); err == nil {
				t.Fatalf("accepted %s", tc)
			}
		}
	})
	if len(good.workflow.Stages) < 16*6 {
		t.Fatal("missing turns")
	}
	for _, slot := range []string{"decision", "state", "result", "source"} {
		w := good.workflow.Clone()
		bad := w.Stages["r2_update"].Context.Artifacts
		bad[slot] = bad[map[string]string{"decision": "source", "source": "state", "state": "decision", "result": "decision"}[slot]]
		raw, err := resolved.EncodeResolvedWorkflowSnapshot(w)
		if err == nil {
			_, err = resolved.DecodeResolvedWorkflowSnapshot(raw)
		}
		if err == nil {
			t.Fatalf("unbound %s", slot)
		}
	}
}

func TestRepeatMemoryNamespaceInPrivateCalls(t *testing.T) {
	root := copyCoreFixture(t)
	for _, name := range []string{"research-propose.yaml", "research-read.yaml"} {
		doc := string(readFile(t, "testdata/workflow-call/"+name))
		doc = strings.Replace(doc, "research_producer@1}", "research_producer@1, memoryNamespace: journal}", 1)
		writeFile(t, filepath.Join(root, "workflows", name), []byte(doc))
	}
	template := string(readFile(t, "../../tests/e2e/testdata/research-cycle/producer.yaml"))
	template = strings.Replace(template, "  toolsets:", "  toolsets:\n  - {ref: memory-tools@1, tools: [read_memory, write_memory]}", 1)
	writeFile(t, filepath.Join(root, "agent-templates/research_producer.yaml"), []byte(template))
	writeFile(t, filepath.Join(root, "instructions/research-fixture.md"), []byte("Track the selected observation."))
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	doc := string(readFile(t, "testdata/workflow-call/research-update.yaml"))
	candidate, err := catalog.prepareWorkflowDocument(doc)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, stage := range candidate.workflow.Stages {
		if agent, ok := stage.Agents["producer"]; ok {
			if agent.MemoryNamespace == nil || *agent.MemoryNamespace != strings.TrimSuffix(agent.Namespace, "producer")+"journal" || seen[*agent.MemoryNamespace] {
				t.Fatalf("private namespace collision for %s", agent.Namespace)
			}
			seen[*agent.MemoryNamespace] = true
		}
	}
	if len(seen) < 4 {
		t.Fatalf("expected separate calls for both actions and iterations, got %v", seen)
	}
}
