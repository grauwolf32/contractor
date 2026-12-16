package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
)

func TestWorkerCheckpointWorkflow(t *testing.T) {
	raw, err := os.ReadFile("../../testdata/human-input/author.yaml")
	if err != nil {
		t.Fatal(err)
	}
	for _, change := range [][2]string{
		{"", ""},
		{"askHuman: {", "askHuman: {maxQuestions: 1, "},
		{"askHuman: {", "askHuman: {maxQuestions: 2, "},
		{"askHuman: {", "askHuman: {maxQuestions: 0, "},
		{"askHuman: {", "askHuman: {maxQuestions: 3, "},
		{"askHuman: {", "askHuman: {maxQuestions: null, "},
		{"askHuman: {", "askHuman: {maxQuestions: '2', "},
		{"json, both", "json, json"},
		{"timeoutSeconds: 3600", "timeoutSeconds: 0"},
		{"askHuman: {", "askHuman: {unknown: true, "},
		{"planner: passthrough@1", "session: shared\n      planner: passthrough@1"},
	} {
		root := copyCoreFixture(t)
		for dir, file := range map[string]string{"instructions": "question-writer.md", "agent-templates": "question-writer.yaml"} {
			b, err := os.ReadFile("../../testdata/human-input/" + file)
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(filepath.Join(root, dir, file), b, 0600); err != nil {
				t.Fatal(err)
			}
		}
		data := strings.Replace(string(raw), change[0], change[1], 1)
		if err := os.WriteFile(filepath.Join(root, "workflows", "author.yaml"), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
		stages := 3
		if strings.Contains(change[1], "maxQuestions: 2") {
			stages = 5
		}
		if change[0] != "" && stages == 3 && !strings.Contains(change[1], "maxQuestions: 1") {
			if err == nil {
				t.Fatalf("accepted %q", change)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		w, err := catalog.Workflow("ask-author@1")
		if err != nil {
			t.Fatal(err)
		}
		encoded, err := resolved.EncodeResolvedWorkflowSnapshot(w)
		if err != nil {
			t.Fatal(err)
		}
		restored, err := resolved.DecodeResolvedWorkflowSnapshot(encoded)
		if err != nil {
			t.Fatal(err)
		}
		source := restored.Stages[restored.EntryStage]
		choice, err := source.SelectQuestion()
		if err != nil || len(restored.Stages) != stages || source.On.Succeeded.Kind != resolved.TransitionSucceed {
			t.Fatal("missing choice", err)
		}
		target := restored.Stages[choice.Next].On.Succeeded.NextStage
		receiver := restored.Stages[target]
		receiver.Objective = "different"
		restored.Stages[target] = receiver
		if resolved.ValidateWorkflowGraph(restored) == nil {
			t.Fatal("accepted changed author")
		}
	}
}
