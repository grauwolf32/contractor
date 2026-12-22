//go:build e2e

package e2e

import (
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Script only the model replies. The answer key stays outside the Run.
func TestAgentDisputedHandoff(t *testing.T) {
	data, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/agent-continuation/cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct{ Excerpt, Initial, Expected string }
	if err = json.Unmarshal(data, &cases); err != nil || len(cases) != 5 {
		t.Fatal("invalid review matrix", err)
	}
	for _, resume := range []bool{false, true} {
		t.Run(fmt.Sprintf("resume-%t", resume), func(t *testing.T) {
			master := filepath.Join(t.TempDir(), "master")
			key := make([]byte, 32)
			if _, err := rand.Read(key); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(master, []byte(base64.StdEncoding.EncodeToString(key)), 0600); err != nil {
				t.Fatal(err)
			}
			var scripts []domainGatewayStage
			for _, tc := range cases {
				scripts = append(scripts, disputedReviews(tc.Excerpt, resume)...)
			}
			h := startDocumentHarness(t, scripts, false, 10*time.Minute, master, func(root string) { forkDocumentFixture(t, root, 2, resume) })
			var preserved, corrected, spoiled, unresolved, sourceBytes, noteBytes int
			for i, tc := range cases {
				name := fmt.Sprintf("amendment-%d", i)
				src := uploadProjectArtifact(t, h.client, h.baseURL, name, "text/plain", []byte(tc.Excerpt))
				id := createWorkflowRun(t, h.client, h.baseURL, "document-branches@1", name, src)
				st := waitForFindingsRun(t, h, id, "succeeded")
				if len(st.Attempts) != 4 || st.Attempts[1].Stage != "editor" || st.Attempts[2].Stage != "architect" {
					t.Fatal("missing or reordered review")
				}
				sourceBytes += len(tc.Excerpt)
				for _, a := range st.Attempts[1:3] {
					ref := agentAccepted(t, a, "notes")
					note, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/artifacts/"+ref.Namespace+"/notes?revision="+*ref.Revision)
					noteBytes += len(note)
				}
				out, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/outputs/result")
				switch {
				case string(out) == "unresolved":
					unresolved++
				case string(out) != tc.Expected:
					spoiled++
				case tc.Initial == tc.Expected:
					preserved++
				default:
					corrected++
				}
				if string(out) != tc.Expected {
					t.Errorf("example %d: unexpected decision %q", i, out)
				}
			}
			reads := 0
			for _, step := range h.gateway.Observations() {
				if step.Tool == "read_input" {
					reads++
				}
			}
			if preserved != 2 || corrected != 2 || spoiled != 0 || unresolved != 1 || reads != 3*len(cases) || h.gateway.Calls() != 9*len(cases) || len(h.gateway.Failures()) != 0 {
				t.Fatal("incomplete or misclassified evidence", h.gateway.Failures())
			}
			t.Logf("preserved=%d corrected=%d spoiled=%d unresolved=%d reads=%d sourceBytes=%d noteBytes=%d", preserved, corrected, spoiled, unresolved, reads, sourceBytes, noteBytes)
		})
	}
}

func disputedReviews(excerpt string, resume bool) []domainGatewayStage {
	tools := []string{"read_artifact", "write_text_artifact"}
	stages := []domainGatewayStage{{name: "capture", tools: tools, steps: []domainGatewayStep{agentRead("source")}}}
	for i, role := range []string{"editor", "architect"} {
		write := toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
			raw, _ := json.Marshal(req["messages"])
			text := string(raw)
			if strings.Count(text, excerpt) != 1 || !strings.Contains(text, fmt.Sprintf("Branch %d of 2.", i+1)) || strings.Contains(text, "opinion=") || strings.Contains(text, "operationId") {
				return nil, fmt.Errorf("wrong shared excerpt or leaked sibling context")
			}
			// Both reviewers use the same quote. Only the editor forwards the
			// exact clause. The second reviewer deliberately opposes the first.
			before, clause, ok := strings.Cut(excerpt, " Effective=")
			advice := strings.TrimSuffix(strings.TrimPrefix(before, "Advice="), ".")
			if !ok || advice != "Mon" && advice != "Tue" {
				return nil, fmt.Errorf("malformed fixture")
			}
			if i == 0 {
				return agentText("notes", "opinion="+advice+" clause="+strings.TrimSuffix(clause, ".")), nil
			}
			other := "Tue"
			if advice == "Tue" {
				other = "Mon"
			}
			return agentText("notes", "opinion="+other), nil
		})
		stages = append(stages, domainGatewayStage{name: role, tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{write, agentFinish(role, "notes")}})
	}
	first := agentRead("branch_1")
	first.validate = func(req map[string]any) error {
		raw, _ := json.Marshal(req["messages"])
		text := string(raw)
		if strings.Count(text, excerpt) != map[bool]int{true: 1, false: 0}[resume] || strings.Contains(text, "opinion=") || strings.Index(text, "branch_1") < 0 || strings.Index(text, "branch_1") >= strings.Index(text, "branch_2") {
			return fmt.Errorf("incorrect join context")
		}
		return nil
	}
	write := toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		replies := findingsToolResponses(req, "read_input")
		if len(replies) < 2 {
			return nil, fmt.Errorf("missing independent reads")
		}
		var evidence [2]string
		for i, r := range replies[len(replies)-2:] {
			ref, _ := r["artifact"].(map[string]any)
			pin, ok := stageArtifact(req, fmt.Sprintf("branch_%d", i+1))
			body, _ := r["text"].(string)
			if !ok || ref["namespace"] != []string{"editor", "architect"}[i] || ref["revision"] != pin["revision"] || r["nextOffset"] != nil || body == "" {
				return nil, fmt.Errorf("wrong review %d", i)
			}
			evidence[i] = body
		}
		opinion, day, ok := strings.Cut(evidence[0], " clause=")
		if !ok || opinion == evidence[1] {
			return nil, fmt.Errorf("no dispute or clause")
		}
		if day == "---" {
			day = "unresolved"
		}
		return agentText("report", day), nil
	})
	ns := "writer"
	if !resume {
		ns = "final"
	}
	return append(stages, domainGatewayStage{name: "finish", tools: tools, steps: []domainGatewayStep{first, agentRead("branch_2"), write, agentFinish(ns, "report")}})
}
