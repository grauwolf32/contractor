//go:build e2e

package uistack

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBrowserAskHumanResume(t *testing.T) {
	t.Run("held", func(t *testing.T) { runBrowserStack(t, "ask-human-held") })
	t.Run("replacement", func(t *testing.T) { runBrowserStack(t, "ask-human") })
}

func stageQuestionAuthor(t *testing.T, root, config string) {
	t.Helper()
	for dir, file := range map[string]string{"instructions": "question-writer.md", "workflows": "author.yaml", "agent-templates": "question-writer.yaml"} {
		data, err := os.ReadFile(filepath.Join(root, "testdata", "human-input", file))
		if err != nil {
			t.Fatal(err)
		}
		if dir == "workflows" {
			data = bytes.Replace(data, []byte("modelPolicy: worker@1"), []byte("modelPolicy: ui-worker@1"), 1)
		}
		if err = os.WriteFile(filepath.Join(config, dir, file), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func authorStages(held bool) []gatewayStage {
	const question = "How should the river report be formatted?"
	const sentence = "Rivers run downhill."
	const document = "# Rivers\n\n" + sentence + "\n\n" + `{"subject":"Rivers","direction":"downhill"}`
	author := []string{"ask_human", "read_artifact", "read_input", "write_text_artifact"}
	read := toolGatewayStep("read_input", fixedArguments(map[string]any{"name": "source"}))
	ask := toolGatewayStep("ask_human", fixedArguments(map[string]any{"question": question}))
	write := func(resumed bool) gatewayStep {
		return toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
			data, _ := json.Marshal(req["messages"])
			history := string(data)
			if strings.Count(history, sentence) != 1 || strings.Contains(history, "conversation-") {
				return nil, errors.New("source history changed")
			}
			if resumed && (strings.Count(history, question) != 1 || strings.Count(history, "both") != 1 || !strings.Contains(history, "ask_human")) {
				return nil, errors.New("expected a single answered question")
			}
			if !resumed && strings.Contains(history, question) {
				return nil, errors.New("unrelated Run saw owner input")
			}
			return map[string]any{"name": "copied", "media_type": "text/plain", "text": document}, nil
		})
	}
	finish := finalGatewayStep("Done", map[string]artifactBinding{"copied": {namespace: "builder", name: "copied"}})
	stages := []gatewayStage{
		{name: "source", tools: author, steps: []gatewayStep{read, ask}},
		{name: "uninterrupted", tools: author, steps: []gatewayStep{read, write(false), finish}},
		{name: "receiver", tools: []string{"read_artifact", "read_input", "write_text_artifact"}, steps: []gatewayStep{write(true), finish}},
	}
	if held {
		// The uninterrupted Run can use the single slot only after the reply.
		stages[1], stages[2] = stages[2], stages[1]
	}
	return stages
}

// Only content-free identities, usage and release evidence go to the report.
func (s *uiStack) verifyQuestionAuthor(held bool) {
	t := s.t
	t.Helper()
	calls, completed, failures := s.modelGateway.snapshot()
	if calls != 7 || completed != 3 || len(failures) > 0 {
		t.Fatal("unexpected scripted requests", calls, completed, failures)
	}
	rows, err := s.pool.Query(s.ctx, `SELECT a.allocation_id,a.runtime_agent_instance_id,e.stage_execution_id,
   e.admitted_at IS NOT NULL,a.release_completed_at IS NOT NULL,
   (m.metrics#>>'{workers,builder,metrics,modelCalls}')::int,m.known_tokens
 FROM workflow_runs r JOIN stage_executions e USING(run_id)
 JOIN stage_allocations a USING(stage_execution_id) JOIN stage_metrics m USING(stage_execution_id)
 WHERE r.workflow_name='ask-author' ORDER BY a.created_at`)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	wantCalls := []int{2, 3, 2}
	if held {
		wantCalls = []int{4, 3}
	}
	var ids, instances []string
	for rows.Next() {
		var id, instance, stage string
		var admitted, released bool
		var n, tokens int
		if err := rows.Scan(&id, &instance, &stage, &admitted, &released, &n, &tokens); err != nil {
			t.Fatal(err)
		}
		t.Logf("stage=%s allocation=%s instance=%s admitted=%t released=%t modelCalls=%d tokens=%d", stage, id, instance, admitted, released, n, tokens)
		if !admitted || !released || len(ids) >= len(wantCalls) || n != wantCalls[len(ids)] || tokens != 16*n {
			t.Fatal("physical accounting")
		}
		ids = append(ids, id)
		instances = append(instances, instance)
	}
	if rows.Err() != nil || len(ids) != len(wantCalls) || instances[0] != instances[1] {
		t.Fatal("allocation identity", rows.Err())
	}
	if !held && (ids[0] == ids[2] || instances[1] == instances[2]) {
		t.Fatal("expected a replacement allocation on another Runtime")
	}
	var decisions int
	if err := s.pool.QueryRow(s.ctx, `SELECT count(*) FROM mutation_receipts WHERE operation='input.answer'`).Scan(&decisions); err != nil || decisions != 1 {
		t.Fatal("answer count", decisions, err)
	}
	var outputs []string
	if err := s.pool.QueryRow(s.ctx, `SELECT array_agg(revision ORDER BY created_at) FROM artifact_binding_revisions WHERE scope_kind='run' AND namespace='outputs' AND name='result'`).Scan(&outputs); err != nil || len(outputs) != 2 {
		t.Fatal("result revisions", err)
	}
	t.Logf("accepted answers=%d output revisions=%v", decisions, outputs)
}
