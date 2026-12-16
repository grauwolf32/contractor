package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestWorkerCheckpointReportTools(t *testing.T) {
	root := forkConfigRoot(t)
	writer := string(readFile(t, "../../testdata/context-fork/writer.yaml"))
	for name, tools := range map[string]string{
		"reader":    "read_artifact",
		"publisher": "read_artifact, write_artifact",
		"file_only": "write_artifact",
	} {
		template := strings.Replace(writer, "name: fork_writer", "name: "+name, 1)
		template = strings.Replace(template, "    - {ref: text-artifacts@1, tools: [write_text_artifact]}", "", 1)
		template = strings.Replace(template, "[read_artifact]", "["+tools+"]", 1)
		if err := os.WriteFile(filepath.Join(root, "agent-templates", name+".yaml"), []byte(template), 0600); err != nil {
			t.Fatal(err)
		}
	}
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	question := strings.NewReplacer("question_writer@1", "fork_writer@1", "question-writer.md", "fork-writer.md").Replace(string(readFile(t, "../../testdata/human-input/author.yaml")))
	fork := string(readFile(t, "../../testdata/context-fork/fork.yaml"))
	if _, err := catalog.prepareWorkflowDocument(strings.Replace(fork, "fork_editor@1", "file_only@1", 1)); err == nil || !strings.Contains(err.Error(), "write_text_artifact") {
		t.Errorf("expected a missing writer in the branch, got %v", err)
	}
	fresh := strings.NewReplacer("resume: true", "resume: false", "namespace: writer, name: report", "namespace: final, name: report").Replace(fork)
	// A capture with no result slot needs only a reader. The fresh join owns its report.
	fresh = strings.Replace(fresh, "fork_writer@1", "reader@1", 1)
	fresh = strings.Replace(fresh, "template: fork_writer@1", "template: fork_writer@1, namespace: final", 1)
	for name, raw := range map[string]string{
		"question":  question,
		"follow-up": strings.Replace(question, "askHuman: {", "askHuman: {maxQuestions: 2, ", 1),
		"resumed":   fork,
		"fresh":     fresh,
	} {
		t.Run(name, func(t *testing.T) {
			valid, err := catalog.prepareWorkflowDocument(raw)
			if err != nil {
				t.Fatal(err)
			}
			for _, template := range []string{"reader@1", "publisher@1"} {
				if _, err := catalog.prepareWorkflowDocument(strings.ReplaceAll(raw, "fork_writer@1", template)); err == nil || !strings.Contains(err.Error(), "write_text_artifact") {
					t.Errorf("expected a missing writer with %s, got %v", template, err)
				}
			}
			// Change all copies together so equality of the pinned author still holds.
			w := valid.workflow.Clone()
			for _, stage := range w.Stages {
				for key, agent := range stage.Agents {
					if agent.Template.Ref.TemplateID == "fork_writer" {
						agent.Template.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "run-artifacts", Version: "1"}, Tools: []string{"read_artifact"}}}
						stage.Agents[key] = agent
					}
				}
			}
			data, err := resolved.EncodeResolvedWorkflowSnapshot(w)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := resolved.DecodeResolvedWorkflowSnapshot(data); err == nil || !strings.Contains(err.Error(), "write_text_artifact") {
				t.Errorf("expected a missing writer in the Workflow snapshot, got %v", err)
			}
			stage := w.EntryStage
			if w.Stages[stage].Fork != nil {
				stage = "finish"
			}
			record, err := json.Marshal(w.Stages[stage])
			if err != nil {
				t.Fatal(err)
			}
			if _, err := resolved.DecodeResolvedStageSnapshot(record); err == nil || !strings.Contains(err.Error(), "write_text_artifact") {
				t.Errorf("expected a missing writer in the Stage record, got %v", err)
			}
		})
	}
}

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
