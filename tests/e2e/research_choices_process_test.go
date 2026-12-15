//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Match the actual tool response in the next model input. Compare encoded
// scalars, since converting to text here would hide a type regression.
func optionArguments(value any) func(map[string]any) (map[string]any, error) {
	return func(req map[string]any) (map[string]any, error) {
		args := map[string]any{"reason": "Instrument log"}
		var found bool
		walkDomainJSON(req["messages"], func(obj map[string]any) {
			opts, ok := obj["options"].([]any)
			if !ok || len(opts) != 4 {
				return
			}
			if _, leaked := obj["predictions"]; leaked {
				return
			}
			for _, o := range opts {
				option, _ := o.(map[string]any)
				want, _ := json.Marshal(value)
				got, _ := json.Marshal(option["value"])
				if value == nil {
					found = true
					return
				}
				if string(got) == string(want) && option["id"] != nil {
					found = true
					args["option_id"] = option["id"]
				}
			}
		})
		if !found {
			return nil, fmt.Errorf("selected option %q absent", fmt.Sprint(value))
		}
		return args, nil
	}
}

func researchExchange(ns, reader, writer, slot string, write domainGatewayStep) domainGatewayStage {
	return domainGatewayStage{name: ns, tools: []string{reader, writer}, steps: []domainGatewayStep{
		toolGatewayStep(reader, fixedArguments(map[string]any{})), write,
		finalGatewayStep("Saved "+slot, map[string]domainArtifactBinding{slot: {namespace: ns, name: slot}}),
	}}
}

func testResearchChoices(t *testing.T) {
	domain := []any{false, 0, "false", "0"}
	cases := [][]any{{false, 0}, {"false", "0"}, {false, nil}}
	var scripts []domainGatewayStage
	for _, answers := range cases {
		draft := "record_research_draft"
		scripts = append(scripts, researchExchange("r1_execute_c1_author", "read_research_context", draft, "draft", toolGatewayStep(draft, fixedArguments(map[string]any{"text": "Typed meter versus text meter."}))))
		proposals := []any{}
		for i, typ := range []string{"typed", "text"} {
			proposals = append(proposals, map[string]any{"rule": typ, "scope": "test meter", "assumptions": "fixed", "forecasts": []any{map[string]any{"check": "first", "value": domain[i*2]}, map[string]any{"check": "second", "value": domain[1+i*2]}}})
		}
		propose := "record_research_candidates"
		scripts = append(scripts, researchExchange("r1_execute_c1_interpreter", "read_research_context", propose, "proposals", toolGatewayStep(propose, fixedArguments(map[string]any{"candidates": proposals, "reason": "measure formats"}))))
		for i, answer := range answers {
			writer := "record_research_choice"
			scripts = append(scripts, researchExchange(fmt.Sprintf("r%d_execute_c2_observer", 2+i), "read_research_options", writer, "observation", toolGatewayStep(writer, optionArguments(answer))))
		}
		writer := "record_research_review"
		citations := []string{"first"}
		if answers[1] != nil {
			citations = append(citations, "second")
		}
		record := toolGatewayStep(writer, fixedArguments(map[string]any{"decision": "insufficient", "candidate": "", "observations": citations, "reason": "Need another instrument."}))
		record.validate = func(req map[string]any) error {
			seen := map[string]string{}
			walkDomainJSON(req["messages"], func(o map[string]any) {
				if v, ok := o["observed"]; ok {
					b, _ := json.Marshal(v)
					seen[fmt.Sprint(o["id"])] = string(b)
				}
			})
			if len(seen) != len(citations) {
				return fmt.Errorf("reviewer saw %v", seen)
			}
			for i, k := range citations {
				b, _ := json.Marshal(answers[i])
				if seen[k] != string(b) {
					return fmt.Errorf("bad reviewer value for %s", k)
				}
			}
			return nil
		}
		scripts = append(scripts, researchExchange("r3_last", "read_research_context", writer, "review", record))
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 8*time.Minute, nil)
	source := []byte(`{"material":"Compare two meter formats.","checks":[{"id":"first","group":"x","question":"First signal?","outcomes":[false,0,"false","0"]},{"id":"second","group":"y","question":"Second signal?","outcomes":[false,0,"false","0"]}]}`)
	state := []byte(fmt.Sprintf(`{"schema":"contractor.research.state.v1","goal":"Identify the meter","sourceDigest":%q,"turn":0,"candidates":[],"observations":[],"history":[],"menu":[{"action":"explore","target":"meter@1"}]}`, contentdigest.Bytes(source)))
	inputs := map[string]artifactRef{}
	for name, data := range map[string][]byte{"source": source, "state": state} {
		inputs[name] = uploadProjectArtifact(t, h.client, h.baseURL, name, "application/json", data)
	}
	for c, answers := range cases {
		key := fmt.Sprintf("typed-%d", c)
		readings := map[string]any{}
		for i, v := range answers {
			if v != nil {
				raw, _ := json.Marshal(v)
				readings[[]string{"first", "second"}[i]] = map[string]any{"group": []string{"x", "y"}[i], "question": []string{"First signal?", "Second signal?"}[i], "material": "Meter value: " + string(raw)}
			}
		}
		doc, _ := json.Marshal(readings)
		inputs["measurements"] = uploadProjectArtifact(t, h.client, h.baseURL, key, "application/json", doc)
		url := researchRun(t, h, "research-simple@5", key, inputs)
		last, _ := download(t, h.client, url+"r3_update/state")
		var final struct {
			Observations []struct {
				ID       string
				Observed json.RawMessage
			}
		}
		if err := json.Unmarshal(last, &final); err != nil {
			t.Fatal(err)
		}
		expected := 0
		for i, v := range answers {
			raw, _ := download(t, h.client, fmt.Sprintf("%sr%d_selected/copied", url, 2+i))
			var result struct {
				Kind     string
				Observed json.RawMessage
			}
			if err := json.Unmarshal(raw, &result); err != nil {
				t.Fatal(err)
			}
			if v == nil {
				if result.Kind != "inconclusive" || result.Observed != nil {
					t.Fatalf("spurious reading %s", raw)
				}
				continue
			}
			want, _ := json.Marshal(v)
			if result.Kind != "reading" || string(result.Observed) != string(want) || len(final.Observations) <= i || string(final.Observations[i].Observed) != string(want) {
				t.Fatalf("reading changed %s", raw)
			}
			expected++
		}
		if len(final.Observations) != expected {
			t.Fatal("incorrect number of readings")
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
		t.Fatal(h.gateway.Failures())
	}
}
