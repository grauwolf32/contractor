//go:build e2e

package e2e

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/jackc/pgx/v5/pgxpool"
)

func advanceAgentMaterial(h *findingsHarness, project string, ref artifactRef, text string) (artifactRef, error) {
	req, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+project+"/artifacts/"+ref.Namespace+"/"+ref.Name, strings.NewReader(text))
	if err != nil {
		return artifactRef{}, err
	}
	req.Header.Set("Authorization", "Bearer "+publicToken)
	req.Header.Set("Content-Type", "text/plain")
	req.Header.Set("If-Match", strconv.Quote(*ref.Revision))
	resp, err := h.client.Do(req)
	if err != nil {
		return artifactRef{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return artifactRef{}, fmt.Errorf("advance material: %s", resp.Status)
	}
	rev := strings.Trim(resp.Header.Get("ETag"), "\"")
	if rev == "" || rev == *ref.Revision {
		return artifactRef{}, fmt.Errorf("no new revision")
	}
	ref.Revision = &rev
	return ref, nil
}

func TestAgentArtifactRevisionHandoff(t *testing.T) {
	const before = "14 A\n16 A"
	const after = "14 A\n16 B"
	const concurrent = "14 C\n16 A"
	const want = "14 C\n16 B"
	// A second editor uses its own store client. Only the original Worker
	// participates in the Gateway conversation.
	var h *findingsHarness
	compete := func(previous *string, body string) error {
		pool, err := pgxpool.New(h.ctx, h.databaseURL)
		if err != nil {
			return err
		}
		defer pool.Close()
		var id string
		if err = pool.QueryRow(h.ctx, `SELECT run_id FROM workflow_runs`).Scan(&id); err != nil {
			return err
		}
		scope, err := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool)).Run(id)
		if err != nil {
			return err
		}
		_, err = scope.Write(h.ctx, contracts.ArtifactRef{Namespace: "writer", Name: "draft"}, artifacts.Payload{MediaType: "text/plain", Data: []byte(body)}, previous)
		return err
	}
	list := toolGatewayStep("list_artifacts", fixedArguments(map[string]any{"namespace": "writer"}))
	list.validate = func(req map[string]any) error {
		in, err := assignedText(req, "source", "correction")
		if err != nil {
			return err
		}
		if in["source"] != before || in["correction"] != after {
			return fmt.Errorf("distinct assignments collapsed")
		}
		return compete(nil, before)
	}
	write := toolGatewayStep("write_text_artifact", fixedArguments(agentText("draft", "must not replace")))
	write.validate = func(req map[string]any) error {
		observed := findingsToolResponses(req, "list_artifacts")
		if len(observed) != 1 {
			return fmt.Errorf("no list response")
		}
		rows, _ := observed[0]["artifacts"].([]any)
		if len(rows) != 1 {
			return fmt.Errorf("expected one listed draft")
		}
		meta, _ := rows[0].(map[string]any)
		if meta["namespace"] != "writer" || meta["name"] != "draft" || meta["revision"] != nil {
			return fmt.Errorf("listing must carry only the draft address")
		}
		return nil
	}
	conflict := func(req map[string]any) error {
		writes := findingsToolResponses(req, "write_text_artifact")
		if len(writes) == 0 {
			return fmt.Errorf("missing write response")
		}
		detail, _ := writes[len(writes)-1]["error"].(map[string]any)
		if detail["code"] != "artifact_conflict" {
			return fmt.Errorf("expected conflict, got %v", detail["code"])
		}
		return nil
	}
	read := func(limit int) domainGatewayStep {
		return toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "writer", "name": "draft", "limit": limit}))
	}
	first := read(1)
	first.validate = conflict
	stale := toolGatewayStep("write_text_artifact", fixedArguments(agentText("draft", after)))
	stale.validate = func(req map[string]any) error {
		ref, ok := lastExactArtifact(req, "writer", "draft")
		if !ok {
			return fmt.Errorf("missing initial read revision")
		}
		rev := ref["revision"].(string)
		return compete(&rev, concurrent)
	}
	next := toolGatewayStep("read_artifact", func(req map[string]any) (map[string]any, error) {
		if err := conflict(req); err != nil {
			return nil, err
		}
		reads := findingsToolResponses(req, "read_artifact")
		if len(reads) != 3 || reads[2]["text"] != "14 A\n" || reads[2]["nextOffset"] == nil {
			return nil, fmt.Errorf("unexpected first page")
		}
		return map[string]any{"namespace": "writer", "name": "draft", "offset": reads[2]["nextOffset"]}, nil
	})
	mixed := toolGatewayStep("write_text_artifact", fixedArguments(agentText("draft", after)))
	mixed.validate = func(req map[string]any) error {
		pages := findingsToolResponses(req, "read_artifact")
		if len(pages) != 4 || pages[3]["text"] != "16 A" {
			return fmt.Errorf("missing second page")
		}
		old, _ := pages[2]["artifact"].(map[string]any)
		moved, _ := pages[3]["artifact"].(map[string]any)
		if old["revision"] == moved["revision"] {
			return fmt.Errorf("head did not move")
		}
		return nil
	}
	restart := read(2)
	restart.validate = func(req map[string]any) error {
		writes := findingsToolResponses(req, "write_text_artifact")
		if len(writes) != 3 {
			return fmt.Errorf("missing mixed replacement")
		}
		detail, _ := writes[2]["error"].(map[string]any)
		if detail["code"] != "tool_input_invalid" || !strings.Contains(fmt.Sprint(detail["message"]), "reread") {
			return fmt.Errorf("mixed replacement was not fenced")
		}
		return nil
	}
	reconcile := toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		pages := findingsToolResponses(req, "read_artifact")
		if len(pages) != 5 || pages[4]["text"] != concurrent {
			return nil, fmt.Errorf("competing edit lost")
		}
		head, _, _ := strings.Cut(pages[4]["text"].(string), "\n")
		_, tail, _ := strings.Cut(pages[1]["text"].(string), "\n")
		return agentText("draft", head+"\n"+tail), nil
	})
	writer := domainGatewayStage{name: "editor", tools: []string{"list_artifacts", "read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{
		agentRead("source"), agentRead("correction"), list, write, first, stale, next, mixed, restart, reconcile, agentFinish("writer", "draft"),
	}}
	received := make(chan string, 1)
	reader := domainGatewayStage{name: "reader", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{agentRead("draft"), toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		data, err := assignedText(req, "draft")
		if err != nil {
			return nil, err
		}
		ref, _ := stageArtifact(req, "draft")
		received <- ref["revision"].(string)
		return agentText("report", data["draft"]), nil
	}), agentFinish("reader", "report")}}
	h = startConfiguredFindingsHarness(t, []domainGatewayStage{writer, reader}, func(root string) {
		installHandoff(t, root, handoffPath{Name: "revision", Writer: true})
		agentFixture(t, root, "agent-artifact-reads/writer.yaml", "agent-templates/handoff_writer.yaml", nil)
	})
	project := createProjectResource(t, h.client, h.baseURL).ProjectID
	old := agentSource(t, h, project, "timetable", before)
	current, err := advanceAgentMaterial(h, project, old, after)
	if err != nil {
		t.Fatal(err)
	}
	run := agentRun(t, h, project, "versioned", "handoff-revision@1", map[string]artifactRef{"source": old, "correction": current})
	status := waitForFindingsRun(t, h, run, "succeeded")
	if len(status.Attempts) != 2 || h.gateway.CompletedStages() != 2 {
		t.Fatal("unexpected attempts")
	}
	ref := agentAccepted(t, status.Attempts[0], "draft")
	if len(received) != 1 || *ref.Revision != <-received {
		t.Fatal("reader did not receive accepted version")
	}
	agentPublication(t, h, project, status, want)
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	var versions int
	if err = pool.QueryRow(h.ctx, `SELECT count(*) FROM artifact_binding_revisions WHERE scope_kind='run' AND scope_id=$1 AND namespace='writer' AND name='draft'`, run).Scan(&versions); err != nil || versions != 3 {
		t.Fatalf("expected initial, competing and reconciled revisions, got %d: %v", versions, err)
	}
}
