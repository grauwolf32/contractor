//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// Only stock and change are source material. The held-out key is checked
// after the Run, never passed to the Gateway or the Workflow.
type stockCase struct {
	ID, Change, Key     string
	Stock               int
	Omit, Mislead, Edit bool
}

type observedRead struct {
	Slot     string `json:"slot"`
	Revision string `json:"revision"`
	Bytes    int    `json:"bytes"`
}

type stockTrace struct {
	ID          string              `json:"id"`
	Path        string              `json:"path"`
	Reads       []observedRead      `json:"reads"`
	Attempts    []string            `json:"attempts"`
	Offered     map[string][]string `json:"offered"`
	Invoked     []string            `json:"invoked"`
	Accepted    map[string]string   `json:"accepted"`
	Turns       int                 `json:"turns"`
	Answer      string              `json:"answer"`
	Publication string              `json:"publication"`
	Target      string              `json:"target,omitempty"`
	Reused      bool                `json:"reused"`
}

func (s *stockTrace) read(req map[string]any, role string, slots ...string) (map[string]string, error) {
	values, err := assignedText(req, slots...)
	if err != nil {
		return nil, err
	}
	for _, slot := range slots {
		ref, ok := stageArtifact(req, slot)
		rev, _ := ref["revision"].(string)
		if !ok || rev == "" || len(values[slot]) > 4096 {
			return nil, fmt.Errorf("missing or oversized %s", slot)
		}
		s.Reads = append(s.Reads, observedRead{role + "/" + slot, rev, len(values[slot])})
	}
	return values, nil
}

func stockWriter(trace *stockTrace, omit, mislead bool) domainGatewayStage {
	steps := []domainGatewayStep{agentRead("source"), agentRead("correction")}
	if !omit {
		steps = append(steps, agentNote("selected", "Old count: Ink 3"))
	}
	steps = append(steps, toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		data, err := trace.read(req, "writer", "source", "correction")
		if err != nil {
			return nil, err
		}
		draft := data["source"]
		if mislead {
			draft = "Paper 3\nInk 99"
		}
		return agentText("draft", draft), nil
	}), agentFinish("writer", "draft"))
	return domainGatewayStage{name: "writer", tools: []string{"read_artifact", "write_memory", "write_text_artifact"}, steps: steps}
}

func stockReader(trace *stockTrace, review, mislead bool) domainGatewayStage {
	slots := []string{"source", "correction"}
	if review {
		slots = append(slots, "draft", "snapshot")
	}
	var steps []domainGatewayStep
	for _, slot := range slots {
		steps = append(steps, agentRead(slot))
	}
	steps = append(steps, toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		data, err := trace.read(req, "reader", slots...)
		if err != nil {
			return nil, err
		}
		if review {
			var snapshot struct {
				Notes []struct{ Name, Content string }
			}
			if json.Unmarshal([]byte(data["snapshot"]), &snapshot) != nil || len(snapshot.Notes) != 1 || snapshot.Notes[0].Name != "selected" || snapshot.Notes[0].Content != "Old count: Ink 3" {
				return nil, fmt.Errorf("missing stale note")
			}
			draft := data["source"]
			if mislead {
				draft = "Paper 3\nInk 99"
			}
			if data["draft"] != draft {
				return nil, fmt.Errorf("wrong branch material")
			}
		}
		_, number, ok := strings.Cut(data["source"], "\nInk ")
		count, err := strconv.Atoi(number)
		if !ok || err != nil {
			return nil, fmt.Errorf("invalid stock row")
		}
		if data["correction"] == "?" {
			return agentText("report", "unresolved"), nil
		}
		delta, err := strconv.Atoi(data["correction"])
		if err != nil {
			return nil, err
		}
		return agentText("report", fmt.Sprintf("Ink %d", count+delta)), nil
	}), agentFinish("reader", "report"))
	return domainGatewayStage{name: "reader", tools: []string{"read_artifact", "write_text_artifact"}, steps: steps}
}

func TestAgentCompositionTransfer(t *testing.T) {
	data, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/agent-composition/matrix.json"))
	if err != nil {
		t.Fatal(err)
	}
	var matrix []stockCase
	if err = json.Unmarshal(data, &matrix); err != nil || len(matrix) != 7 {
		t.Fatal("unexpected comparison matrix", err)
	}
	for _, review := range []bool{false, true} {
		path := handoffPath{Name: "stock"}
		if review {
			path = handoffPath{Name: "checked", Writer: true, Snapshot: true}
		}
		t.Run(path.Name, func(t *testing.T) {
			traces := make([]stockTrace, len(matrix))
			var scripts []domainGatewayStage
			for i, tc := range matrix {
				tr := &traces[i]
				tr.ID, tr.Path = tc.ID, path.Name
				if review {
					scripts = append(scripts, stockWriter(tr, tc.Omit, tc.Mislead))
					if tc.Omit {
						continue
					}
				}
				scripts = append(scripts, stockReader(tr, review, tc.Mislead))
			}
			h := startFindingsHarnessWithBudget(t, scripts, false, 14*time.Minute, func(root string) {
				installHandoff(t, root, path)
				agentFixture(t, root, "agent-composition/worker.md", "instructions/handoff.md", nil)
				src, err := os.ReadFile(filepath.Join(repoRoot(t), "internal/config/testdata/workflow-actions/workflows/preserve_note.yaml"))
				if err != nil {
					t.Fatal(err)
				}
				if err = os.WriteFile(filepath.Join(root, "workflows/preserve_note.yaml"), src, 0600); err != nil {
					t.Fatal(err)
				}
			})
			for i, tc := range matrix {
				observeStock(t, h, tc, &traces[i], review)
			}
			if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
				t.Fatal("incomplete stock comparison", h.gateway.Failures())
			}
		})
	}
}

func observeStock(t *testing.T, h *findingsHarness, tc stockCase, tr *stockTrace, review bool) {
	t.Helper()
	project := createProjectResource(t, h.client, h.baseURL, "stock-"+tc.ID).ProjectID
	input := map[string]artifactRef{
		"source":     agentSource(t, h, project, "sheet", fmt.Sprintf("Paper 3\nInk %d", tc.Stock)),
		"correction": agentSource(t, h, project, "delta", tc.Change),
	}
	occupied := review && tc.Edit
	var head artifactRef
	if occupied {
		head = uploadProjectScopeArtifact(t, h.client, h.baseURL, project, "outputs", "report", "text/plain", []byte("owner draft"))
	}
	start := h.gateway.Calls()
	id := agentRun(t, h, project, tc.ID, "handoff-"+tr.Path+"@1", input)
	if occupied {
		var err error
		head, err = advanceAgentMaterial(h, project, head, "owner edit")
		if err != nil {
			t.Fatal(err)
		}
	}
	state := "succeeded"
	if review && tc.Omit {
		state = "failed"
	}
	st := waitForFindingsRun(t, h, id, state)
	tr.Accepted = make(map[string]string)
	tr.Offered = make(map[string][]string)
	observations := h.gateway.Observations()[start:]
	tr.Turns = len(observations)
	for _, obs := range observations {
		tr.Offered[obs.Stage] = obs.Tools
		if obs.Tool != "<final>" {
			if !slices.Contains(obs.Tools, obs.Tool) {
				t.Fatal("unoffered call", obs.Tool)
			}
			tr.Invoked = append(tr.Invoked, obs.Stage+"/"+obs.Tool)
		}
	}
	pins := map[string]artifactRef{"source": st.Inputs["source"], "correction": st.Inputs["correction"]}
	for _, attempt := range st.Attempts {
		tr.Attempts = append(tr.Attempts, fmt.Sprintf("%s/%d/%s", attempt.Stage, attempt.Attempt, attempt.State))
		if attempt.State != "succeeded" {
			if state != "failed" || attempt.Stage != "snapshot" || attempt.State != "interrupted" || !strings.Contains(string(attempt.Termination), "invalid_request") {
				t.Fatal("unexpected failed stage")
			}
			continue
		}
		slot := map[string]string{"writer": "draft", "snapshot": "snapshot", "reader": "report"}[attempt.Stage]
		ref := agentAccepted(t, attempt, slot)
		tr.Accepted[slot] = *ref.Revision
		pins[slot] = ref
	}
	for _, read := range tr.Reads {
		_, slot, _ := strings.Cut(read.Slot, "/")
		if pins[slot].Revision == nil || *pins[slot].Revision != read.Revision {
			t.Fatal("wrong transfer revision", read.Slot)
		}
	}
	if state == "failed" {
		if len(st.Attempts) != 2 || len(st.Outputs)+len(st.OutputPublications) != 0 || len(tr.Reads) != 2 {
			t.Fatal("missing note advanced")
		}
		tr.Publication = "blocked"
	} else {
		expectedReads := 2
		if review {
			expectedReads = 6
		}
		result, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/outputs/report")
		tr.Answer = string(result)
		if tr.Answer != tc.Key || len(tr.Reads) != expectedReads {
			t.Fatal("wrong stock outcome", tc.ID)
		}
		if occupied {
			assertRunProjectAndPublications(t, st, project, map[string]string{"report": "already_present"})
			assertProjectArtifactBytes(t, h.client, h.baseURL, project, head, []byte("owner edit"), "text/plain")
			head.Revision = nil
			assertProjectArtifactBytes(t, h.client, h.baseURL, project, head, []byte("owner edit"), "text/plain")
		} else {
			target := agentPublication(t, h, project, st, tc.Key)
			tr.Target = *target.Revision
			// The final consumer is an ordinary Run that has only one exact input.
			follow := agentRun(t, h, project, "consume-"+tc.ID, "preserve_note@1", map[string]artifactRef{"note": target})
			other := waitForFindingsRun(t, h, follow, "succeeded")
			consumed, _ := download(t, h.client, h.baseURL+"/v1/runs/"+follow+"/outputs/result")
			if string(consumed) != tr.Answer || len(other.Attempts) != 1 || other.Attempts[0].Metrics != nil || len(other.Inputs) != 1 || other.Inputs["note"].Revision == nil {
				t.Fatal("failed subsequent exact copy")
			}
			tr.Reused = true
		}
		tr.Publication = st.OutputPublications[0].Status
	}
	if h.gateway.Calls() != start+tr.Turns {
		t.Fatal("unexpected calls while reusing material")
	}
	out, err := json.Marshal(tr)
	if err != nil || len(out) > 8192 {
		t.Fatal("unbounded comparison row", err)
	}
	t.Logf("AGENT_SAMPLE %s", out)
}
