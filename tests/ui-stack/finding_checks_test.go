//go:build e2e

package uistack

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
)

// The same disposable HTTP server owns a controlled deployment, independent of
// the scripted model. Both checks must observe actual control/probe responses.
func (g *modelGateway) findingTarget(w http.ResponseWriter, r *http.Request) bool {
	if r.Method != http.MethodGet || (r.URL.Path != "/finding-target/control" && r.URL.Path != "/finding-target/probe") {
		return false
	}
	g.mu.Lock()
	fixed := g.findingTargetFixed
	g.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	value := map[string]any{"fixture": "up"}
	if r.URL.Path == "/finding-target/probe" {
		value = map[string]any{"private_key_exposed": !fixed}
	}
	_ = json.NewEncoder(w).Encode(value)
	return true
}

func findingCheckStage(target string, retest bool) gatewayStage {
	verdict, deployment := "supported", "before fix"
	if retest {
		verdict, deployment = "refuted", "after fix"
	}
	conditions := []string{"Explicitly mapped UI-stack deployment " + deployment + "; unauthenticated GET /finding-target/control and /finding-target/probe"}
	assigned := func(values map[string]any) func(map[string]any) (map[string]any, error) {
		return func(request map[string]any) (map[string]any, error) {
			keys := map[string]bool{}
			walkJSON(request, func(object map[string]any) {
				if tasks, ok := object["tasks"].([]any); ok {
					for _, raw := range tasks {
						if task, ok := raw.(map[string]any); ok {
							if key, ok := task["item_key"].(string); ok {
								keys[key] = true
							}
						}
					}
				}
			})
			if len(keys) != 1 {
				return nil, fmt.Errorf("check must read its one assigned item, got %d", len(keys))
			}
			out, _ := fixedArguments(values)(request)
			for key := range keys {
				out["item_key"] = key
			}
			return out, nil
		}
	}
	steps := []gatewayStep{toolGatewayStep("read_audit_task", fixedArguments(nil))}
	if retest {
		steps = append(steps, toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "inputs", "name": "baseline"})))
	}
	steps = append(steps,
		toolGatewayStep("http_request", fixedArguments(map[string]any{"url": target + "/finding-target/control", "follow_redirects": false})),
		toolGatewayStep("http_request", fixedArguments(map[string]any{"url": target + "/finding-target/probe", "follow_redirects": false})),
		toolGatewayStep("evidence", func(request map[string]any) (map[string]any, error) {
			captures := map[string]bool{}
			control, probe := false, false
			walkJSON(request, func(object map[string]any) {
				id, ok := object["request_id"].(string)
				text, textOK := object["body_preview"].(string)
				if !ok || !textOK || fmt.Sprint(object["status"]) != "200" {
					return
				}
				captures[id] = true
				control = control || strings.Contains(text, `"fixture":"up"`)
				probe = probe || strings.Contains(text, fmt.Sprintf(`"private_key_exposed":%t`, !retest))
			})
			if len(captures) != 2 || !control || !probe {
				return nil, fmt.Errorf("missing actual control/probe for %s", deployment)
			}
			sources := []any{}
			for id := range captures {
				sources = append(sources, map[string]any{"kind": "http", "request_id": id})
			}
			return assigned(map[string]any{"sources": sources, "interpretation": "Observed controlled deployment responses", "tested_conditions": conditions, "limitations": []string{"Controlled fixture only; other deployments and roles were not checked"}})(request)
		}),
		toolGatewayStep("submit_result", assigned(map[string]any{"verdict": verdict, "rationale": "The retained responses establish only the scoped fixture outcome", "limitations": []string{"Controlled fixture only; no global remediation conclusion"}})),
		finalGatewayStep("Finding check recorded", nil),
	)
	return gatewayStage{name: "finding-check-" + deployment, tools: []string{"read_audit_task", "evidence", "submit_result", "submit_results", "http_request", "http_read_body", "http_history", "http_session_set", "http_session_get", "http_session_clear", "read_artifact"}, steps: steps}
}
