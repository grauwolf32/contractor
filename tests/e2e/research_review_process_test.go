//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Freeze one state. Check the actual tool response in the subsequent Worker
// request, including the distinction between an unknown forecast and no reading.
func testResearchReviewViews(t *testing.T) {
	values := []any{false, 0, "0", "false"}
	checks, observations := []any{}, []any{}
	for i := range 5 {
		key := fmt.Sprintf("q%d", i)
		pred := map[string]any{"unknown": "awaiting evidence"}
		if i < len(values) {
			pred = map[string]any{"value": values[i]}
			observations = append(observations, map[string]any{"id": key, "observed": values[i]})
		}
		checks = append(checks, map[string]any{"id": key, "question": key + "?", "group": "meter", "channel": "evidence", "outcomes": values, "predictions": map[string]any{"meter": pred}})
	}
	state, err := json.Marshal(map[string]any{"schema": "contractor.research.state.v1", "goal": "Identify meter readings", "turn": 4,
		"candidates": []any{map[string]any{"key": "meter@2", "reserve": false, "scope": "meters"}},
		"table":      map[string]any{"checks": checks}, "observations": observations, "history": []string{"private history"}})
	if err != nil {
		t.Fatal(err)
	}
	var scripts []domainGatewayStage
	for _, reader := range []string{"read_research_context", "read_research_answers", "read_research_rows", "read_research_context"} {
		tool := "record_research_review"
		answer := toolGatewayStep(tool, fixedArguments(map[string]any{"decision": "sufficient", "candidate": "meter@2", "observations": []string{"q0", "q1", "q2", "q3"}, "reason": "The meter predictions match."}))
		answer.validate = func(req map[string]any) error {
			valid := false
			walkDomainJSON(req["messages"], func(obj map[string]any) {
				rows, ok := obj["checks"].([]any)
				if !ok || len(rows) != 5 || obj["history"] != nil {
					return
				}
				obs, _ := obj["observations"].([]any)
				field := "measuredValue"
				if reader == "read_research_context" {
					field = "observed"
				}
				for i, r := range rows {
					row, _ := r.(map[string]any)
					if row["group"] != "meter" || row["id"] != fmt.Sprintf("q%d", i) {
						return
					}
					preds, _ := row["predictions"].(map[string]any)
					pred, _ := preds["meter"].(map[string]any)
					var reading map[string]any
					if reader == "read_research_rows" {
						reading, _ = row["measurement"].(map[string]any)
						if len(obs) != 0 || reading["available"] != (i < len(values)) {
							return
						}
					} else {
						if len(obs) != 4 {
							return
						}
						if i < len(values) {
							reading, _ = obs[i].(map[string]any)
							if reading["id"] != row["id"] {
								return
							}
						}
					}
					if i == len(values) {
						if reading[field] != nil || pred["unknown"] == nil {
							return
						}
						continue
					}
					got, _ := json.Marshal([]any{pred["value"], reading[field]})
					want, _ := json.Marshal([]any{values[i], values[i]})
					if !bytes.Equal(got, want) {
						return
					}
				}
				valid = true
			})
			if !valid {
				return fmt.Errorf("%s lost a typed answer or an explicit gap", reader)
			}
			return nil
		}
		scripts = append(scripts, researchExchange("last", reader, tool, "review", answer))
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 5*time.Minute, nil)
	inputs := map[string]artifactRef{"state": uploadProjectArtifact(t, h.client, h.baseURL, "review", "application/json", state)}
	for v := 1; v <= len(scripts); v++ {
		url := researchRun(t, h, fmt.Sprintf("research-review@%d", v), fmt.Sprintf("view-%d", v), inputs)
		data, _ := download(t, h.client, url+"outputs/result")
		var review struct {
			Candidate string
			State     struct {
				Digest string
				Ref    struct{ Revision string }
			}
		}
		if json.Unmarshal(data, &review) != nil || review.Candidate != "meter@2" || review.State.Digest != contentdigest.Bytes(state) || review.State.Ref.Revision == "" {
			t.Fatalf("invalid review %s", data)
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
		t.Fatal(h.gateway.Failures())
	}
}
