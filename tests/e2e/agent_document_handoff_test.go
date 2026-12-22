//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"text/template"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

// Only the test process knows the answer keys. The Gateway must compute the
// answer from observed tool replies, including the swapped amendment.
type handoffPath struct {
	Name             string
	Writer, Snapshot bool
}

func agentFixture(t *testing.T, root, source, target string, args any) {
	t.Helper()
	file := filepath.Join(repoRoot(t), "tests/e2e/testdata", source)
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	if args != nil {
		tmpl, err := template.New(source).Option("missingkey=error").Parse(string(data))
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := tmpl.Execute(&out, args); err != nil {
			t.Fatal(err)
		}
		data = out.Bytes()
	}
	if err := os.WriteFile(filepath.Join(root, target), data, 0600); err != nil {
		t.Fatal(err)
	}
}

func installHandoff(t *testing.T, root string, paths ...handoffPath) {
	agentFixture(t, root, "agent-handoff/worker.md", "instructions/handoff.md", nil)
	for _, role := range []handoffPath{{Name: "writer", Writer: true}, {Name: "reader"}} {
		agentFixture(t, root, "agent-handoff/role.yaml.tmpl", "agent-templates/handoff_"+role.Name+".yaml", role)
	}
	for _, path := range paths {
		agentFixture(t, root, "agent-handoff/workflow.yaml.tmpl", "workflows/handoff_"+path.Name+".yaml", path)
	}
}

func agentRun(t *testing.T, h *findingsHarness, project, key, workflow string, inputs map[string]artifactRef) string {
	t.Helper()
	body, err := json.Marshal(map[string]any{"workflow": workflow, "artifacts": inputs})
	if err != nil {
		t.Fatal(err)
	}
	return postProjectRun(t, h.client, h.baseURL, project, key, body, false)
}

func agentSource(t *testing.T, h *findingsHarness, project, name, body string) artifactRef {
	t.Helper()
	return uploadProjectScopeArtifact(t, h.client, h.baseURL, project, "materials", name, "text/plain", []byte(body))
}

func agentRead(name string) domainGatewayStep {
	return toolGatewayStep("read_input", stageReadArguments(name, nil))
}

func agentText(name, body string) map[string]any {
	return map[string]any{"name": name, "text": body, "media_type": "text/plain"}
}

func agentFinish(ns, name string) domainGatewayStep {
	return finalGatewayStep("Saved "+name, map[string]domainArtifactBinding{name: {namespace: ns, name: name}})
}

func assignedText(req map[string]any, names ...string) (map[string]string, error) {
	reads := findingsToolResponses(req, "read_input")
	if len(reads) != len(names) {
		return nil, fmt.Errorf("read %d of %d inputs", len(reads), len(names))
	}
	values := map[string]string{}
	for i, name := range names {
		want, ok := stageArtifact(req, name)
		ref, _ := reads[i]["artifact"].(map[string]any)
		text, textOK := reads[i]["text"].(string)
		if !ok || !textOK || ref["namespace"] != want["namespace"] || ref["name"] != want["name"] || ref["revision"] != want["revision"] || reads[i]["nextOffset"] != nil {
			return nil, fmt.Errorf("incomplete or different assignment %s", name)
		}
		values[name] = text
	}
	return values, nil
}

const checkTime = "Check time. Tentative room A."

func handoffWriter(missing bool) domainGatewayStage {
	steps := []domainGatewayStep{agentRead("source"), agentRead("correction")}
	for _, name := range []string{"private", "selected"} {
		if missing && name == "selected" {
			continue
		}
		steps = append(steps, toolGatewayStep("write_memory", fixedArguments(map[string]any{"name": name, "content": checkTime})))
	}
	steps = append(steps, toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		data, err := assignedText(req, "source", "correction")
		if err != nil {
			return nil, err
		}
		return agentText("draft", data["source"]), nil
	}), agentFinish("writer", "draft"))
	return domainGatewayStage{name: "writer", tools: []string{"read_artifact", "write_text_artifact", "write_memory"}, steps: steps}
}

func handoffReader(path handoffPath, apply func(string, string) (string, error)) domainGatewayStage {
	names := []string{"source", "correction"}
	if path.Writer {
		names = append(names, "draft")
	}
	if path.Snapshot {
		names = append(names, "snapshot")
	}
	var steps []domainGatewayStep
	for _, n := range names {
		steps = append(steps, agentRead(n))
	}
	steps = append(steps, toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		data, err := assignedText(req, names...)
		if err != nil {
			return nil, err
		}
		if path.Writer && data["draft"] != data["source"] {
			return nil, fmt.Errorf("initial draft not preserved")
		}
		if path.Snapshot {
			var snapshot struct {
				Notes []struct{ Name, Content string }
			}
			if json.Unmarshal([]byte(data["snapshot"]), &snapshot) != nil || len(snapshot.Notes) != 1 || snapshot.Notes[0].Name != "selected" || snapshot.Notes[0].Content != checkTime {
				return nil, fmt.Errorf("incorrect selected note")
			}
		} else if _, ok := stageArtifact(req, "snapshot"); ok {
			return nil, fmt.Errorf("unexpected note")
		}
		text, err := apply(data["source"], data["correction"])
		return agentText("report", text), err
	}), agentFinish("reader", "report"))
	return domainGatewayStage{name: "reader", tools: []string{"read_artifact", "write_text_artifact"}, steps: steps}
}

func amendTimetable(source, correction string) (string, error) {
	var after int
	var room string
	if _, err := fmt.Sscanf(correction, "after %d use %s", &after, &room); err != nil {
		return "", err
	}
	rows := strings.Split(source, "\n")
	for i, row := range rows {
		var hour int
		var previous string
		if _, err := fmt.Sscanf(row, "%d %s", &hour, &previous); err != nil {
			return "", err
		}
		if hour > after {
			rows[i] = fmt.Sprintf("%d %s", hour, room)
		}
	}
	return strings.Join(rows, "\n"), nil
}

func agentAccepted(t *testing.T, a runAttempt, slot string) artifactRef {
	t.Helper()
	var result struct{ Artifacts map[string]artifactRef }
	if json.Unmarshal(a.Result, &result) != nil || result.Artifacts[slot].Revision == nil || a.State != "succeeded" {
		t.Fatalf("%s/%d no accepted %s, state=%s termination=%s", a.Stage, a.Attempt, slot, a.State, a.Termination)
	}
	return result.Artifacts[slot]
}

func agentPublication(t *testing.T, h *findingsHarness, project string, status runStatus, want string) artifactRef {
	t.Helper()
	assertRunProjectAndPublications(t, status, project, map[string]string{"report": "published"})
	p := status.OutputPublications[0]
	if !reflect.DeepEqual(p.Source, status.Outputs["report"]) {
		t.Fatal("publication source differs")
	}
	assertProjectArtifactBytes(t, h.client, h.baseURL, project, *p.Target, []byte(want), "text/plain")
	return *p.Target
}

func TestAgentDocumentHandoff(t *testing.T) {
	direct := handoffPath{Name: "direct"}
	draft := handoffPath{Name: "draft", Writer: true}
	notes := handoffPath{Name: "notes", Writer: true, Snapshot: true}
	cases := []struct {
		key             string
		path            handoffPath
		amendment, want string
	}{
		{"direct", direct, "after 15 use B", "14 A\n16 B"},
		{"draft", draft, "after 15 use B", "14 A\n16 B"},
		{"notes", notes, "after 15 use B", "14 A\n16 B"},
		{"changed", notes, "after 15 use C", "14 A\n16 C"},
		{"missing", notes, "after 15 use B", ""},
		{"rejected", draft, "after 15 use C", "14 A\n16 C"},
	}
	var scripts []domainGatewayStage
	for _, c := range cases {
		if c.path.Writer {
			scripts = append(scripts, handoffWriter(c.key == "missing"))
		}
		if c.key != "missing" {
			scripts = append(scripts, handoffReader(c.path, amendTimetable))
		}
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 10*time.Minute, func(root string) { installHandoff(t, root, direct, draft, notes) })
	for _, c := range cases {
		project := createProjectResource(t, h.client, h.baseURL, "project-"+c.key).ProjectID
		const source = "14 A\n16 A"
		inputs := map[string]artifactRef{"source": agentSource(t, h, project, "source", source), "correction": agentSource(t, h, project, "change", c.amendment)}
		if c.key == "rejected" {
			// Last case only, inside this process test's disposable database.
			pool, err := pgxpool.New(h.ctx, h.databaseURL)
			if err != nil {
				t.Fatal(err)
			}
			defer pool.Close()
			if _, err = pool.Exec(h.ctx, `ALTER TABLE artifact_bindings ADD CONSTRAINT fixture_reject_output
    CHECK (scope_kind <> 'project' OR namespace <> 'outputs') NOT VALID`); err != nil {
				t.Fatal(err)
			}
		}
		run := agentRun(t, h, project, c.key, "handoff-"+c.path.Name+"@1", inputs)
		expected := "succeeded"
		if c.key == "missing" {
			expected = "failed"
		}
		status := waitForFindingsRun(t, h, run, expected)
		for _, a := range status.Attempts {
			switch a.Stage {
			case "writer":
				ref := agentAccepted(t, a, "draft")
				data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/artifacts/writer/draft?revision="+*ref.Revision)
				if string(data) != source {
					t.Fatal("wrong draft")
				}
				t.Logf("%s writer/%d assigned+read=source,correction written+accepted=draft@%s delivered=no", c.key, a.Attempt, *ref.Revision)
			case "snapshot":
				if len(a.Resources) > 0 || a.PlannerStartedAt != nil {
					t.Fatal("snapshot used model resources")
				}
				if c.key == "missing" {
					if a.State != "interrupted" || !bytes.Contains(a.Termination, []byte("invalid_request")) {
						t.Fatalf("missing note error lost: %s %s", a.State, a.Termination)
					}
					t.Logf("%s snapshot/%d result=%s termination=%s", c.key, a.Attempt, a.Result, a.Termination)
				} else {
					t.Logf("%s snapshot/%d selected=selected accepted=notes@%s", c.key, a.Attempt, *agentAccepted(t, a, "snapshot").Revision)
				}
			case "reader":
				t.Logf("%s reader/%d draft=%t snapshot=%t assigned+read=source,correction written+accepted=report@%s", c.key, a.Attempt, c.path.Writer, c.path.Snapshot, *agentAccepted(t, a, "report").Revision)
			default:
				t.Fatal("unexpected stage", a.Stage)
			}
		}
		if c.key == "missing" {
			if len(status.Attempts) != 2 || len(status.OutputPublications)+len(status.Outputs) != 0 {
				t.Fatal("missing note advanced")
			}
			continue
		}
		data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/outputs/report")
		if string(data) != c.want {
			t.Fatal("wrong Run result")
		}
		if c.key == "rejected" {
			if len(status.OutputPublications) != 1 {
				t.Fatal("no publication receipt")
			}
			p := status.OutputPublications[0]
			if p.Status != "failed" || p.ErrorCode != "publication_failed" || p.Target != nil || !reflect.DeepEqual(p.Source, status.Outputs["report"]) {
				t.Fatalf("bad failure receipt %+v", p)
			}
			t.Logf("%s delivered=no error=%s", c.key, p.ErrorCode)
		} else {
			target := agentPublication(t, h, project, status, c.want)
			t.Logf("%s delivered=outputs/report@%s", c.key, *target.Revision)
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) != 0 {
		t.Fatal(h.gateway.Failures())
	}
	t.Logf("worker allocations=%d gateway turns=%d", len(scripts), h.gateway.Calls())
}
