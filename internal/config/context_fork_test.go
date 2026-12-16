package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func forkConfigRoot(t *testing.T) string {
	t.Helper()
	root := copyCoreFixture(t)
	for _, role := range []string{"editor", "architect", "writer"} {
		for dest, src := range map[string]string{"agent-templates/fork-" + role + ".yaml": role + ".yaml", "instructions/fork-" + role + ".md": "fork-" + role + ".md"} {
			if err := os.WriteFile(filepath.Join(root, dest), readFile(t, "../../testdata/context-fork/"+src), 0600); err != nil {
				t.Fatal(err)
			}
		}
	}
	return root
}

func TestConversationFork(t *testing.T) {
	catalog, err := LoadUnionReadOnly(forkConfigRoot(t), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	raw := string(readFile(t, "../../testdata/context-fork/fork.yaml"))
	for _, tc := range []struct{ from, to string }{
		{"count: 2", "count: 0"},
		{"count: 2", "count: 9"},
		{"count: 2", "count: 3"},
		{"count: 2", "count: null"},
		{"count: 2", "count: '2'"},
		{"editor, architect", "architect, editor"},
		{"editor, architect", "editor, editor"},
		{"327680", "90000"},
		{"32768}", "128}"},
		{"fork_editor@1", "fork_writer@1"},
		{"resume: true", "resume: null"},
		{"required: true, mediaTypes: [text/plain], from: {namespace: editor", "required: false, mediaTypes: [text/plain], from: {namespace: editor"},
		{"    editor:\n", "    editor:\n      fork: {count: 1, branches: [architect], join: {worker: finish, resume: false}}\n"},
		{"    author:\n", "    author:\n      askHuman: {question: Format, options: [markdown, json], timeoutSeconds: 300}\n"},
		{"stageTimeoutSeconds: 600", ""},
		{"resume: true", "resume: false"}, // A fresh recipient cannot reuse the author's namespace.
	} {
		if _, err := catalog.prepareWorkflowDocument(strings.Replace(raw, tc.from, tc.to, 1)); err == nil {
			t.Errorf("accepted %v", tc)
		}
	}
	repeat := strings.Replace(strings.Replace(raw, "count: 2, branches: [editor, architect]", "count: 8, branches: [editor]", 1), "next: architect", "next: finish", 1)
	repeat = repeat[:strings.Index(repeat, "    architect:\n")] + repeat[strings.Index(repeat, "    finish:\n"):]
	for _, source := range []string{raw, repeat, strings.Replace(repeat, "count: 8", "count: 1", 1)} {
		candidate, err := catalog.prepareWorkflowDocument(source)
		if err != nil {
			t.Fatal(err)
		}
		data, err := resolved.EncodeResolvedWorkflowSnapshot(*candidate.workflow)
		if err != nil {
			t.Fatal(err)
		}
		w, err := resolved.DecodeResolvedWorkflowSnapshot(data)
		if err != nil {
			t.Fatal(err)
		}
		if len(w.Stages["finish"].Context.Artifacts) != len(w.Stages)-2 {
			t.Fatal("missing join inputs")
		}
		bad := w.Clone()
		agents := bad.Stages["editor"].Agents
		editor := agents["editor"]
		editor.ContextManagement = contracts.WorkerContextManagement{Strategy: contracts.ContextStrategyCompact, WorkerCompaction: &contracts.WorkerCompaction{}}
		agents["editor"] = editor
		if resolved.ValidateWorkflowGraph(bad) == nil {
			t.Fatal("accepted compacting branch")
		}

		bad = w.Clone()
		bad.Stages["editor"].Fork.Position++
		if resolved.ValidateWorkflowGraph(bad) == nil {
			t.Fatal("accepted changed branch")
		}
		bad = w.Clone()
		a := bad.Stages["editor"].ExecutionConfig.Agents
		v := a["editor"]
		v.ModelPolicy.Model = "different"
		a["editor"] = v
		if resolved.ValidateWorkflowGraph(bad) == nil {
			t.Fatal("accepted unrelated destination")
		}
	}
}
