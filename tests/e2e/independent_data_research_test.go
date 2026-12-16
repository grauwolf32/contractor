//go:build e2e

package e2e

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Each script controls only the model replies. The Worker must read the
// preceding notebook and run the actual calculation before the next reply.
type dataStudy struct {
	name, question, file, content, start, report string
	tests                                        []dataCheck
}

type dataCheck struct{ plan, script, answer string }

func TestIndependentDataResearchAcrossProductionProcesses(t *testing.T) {
	studies := []dataStudy{
		{name: "early", question: "Do both guides mention Monday?", file: "guide.txt", content: "North: Monday\nSouth: Tuesday\n",
			start: "H1 both guides say Monday. H2 only one does.", report: "Only North says Monday. See data/guide.txt and notes/result-1.md.",
			tests: []dataCheck{{"Count distinct guides with Monday. Expect two or one.",
				"print(sum('Monday' in line for line in open('data/guide.txt')))\n", "1"}}},
		{name: "last", question: "Does the recorded change persist across meters?", file: "meters.csv", content: "meter,before,after\nA,5,8\nB,9,6\nC,2,5\n",
			start: "H1 all meters rose. H2 the average hides different signs.", report: "Two meters rose. B fell. Three readings are insufficient to establish a trend.",
			tests: []dataCheck{
				{"Compare aggregate change against zero.", "import csv\nrows = csv.DictReader(open('data/meters.csv'))\nprint(sum(int(x['after']) - int(x['before']) for x in rows))\n", "3"},
				{"A positive total need not be universal. Count falls to challenge H1.", "import pandas as pd\nd = pd.read_csv('data/meters.csv')\nprint((d.after < d.before).sum())\n", "1"},
				{"Locate the exception and verify its direction from the original rows.", "import csv\nfor m, a, b in list(csv.reader(open('data/meters.csv')))[1:]:\n    if int(b) < int(a): print(m)\n", "B"},
			}},
	}
	for _, study := range studies {
		t.Run(study.name, func(t *testing.T) {
			owner := "research-data-" + randomHex(t, 8)
			stages, files := study.replies()
			// Every allocation gets the same original input and a fresh workspace.
			seen := map[string]bool{}
			for i := range stages {
				steps := stages[i].steps
				steps[0].validate = func(request map[string]any) error {
					raw, _ := json.Marshal(request["messages"])
					if !bytes.Contains(raw, []byte(study.question)) {
						return fmt.Errorf("question missing in %s", stages[i].name)
					}
					return nil
				}
				steps[len(steps)-1].validate = func(request map[string]any) error {
					pubs := findingsToolResponses(request, "write_directory_artifact")
					if len(pubs) != 1 || pubs[0]["name"] != "notebook" {
						return fmt.Errorf("missing notebook in %s", stages[i].name)
					}
					id, err := strategyContainer(t.Context(), owner)
					if err != nil {
						return err
					}
					if seen[id] {
						return fmt.Errorf("reused sandbox in %s", stages[i].name)
					}
					seen[id] = true
					return nil
				}
			}
			h := startFindingsHarnessWithBudget(t, stages, false, 9*time.Minute, nil, func(h *findingsHarness) {
				h.runtimeExtraArguments = []string{"--podman-enabled", "true", "--podman-network-enabled", "false", "--podman-owner", owner,
					"--podman-image", os.Getenv("CONTRACTOR_TEST_PODMAN_IMAGE"), "--podman-image-policy", filepath.Join(repoRoot(t), "runtime/tests/fixtures/math-data/image-policy.json")}
			})
			project := createProjectResource(t, h.client, h.baseURL).ProjectID
			data := uploadProjectScopeArtifact(t, h.client, h.baseURL, project, "sources", "data", "application/zip", auditProgramZip(t, map[string][]byte{study.file: []byte(study.content)}))
			body, err := json.Marshal(map[string]any{"workflow": "research-data@1", "parameters": map[string]string{"question": study.question}, "artifacts": map[string]artifactRef{"data": data}})
			if err != nil {
				t.Fatal(err)
			}
			run := postProjectRun(t, h.client, h.baseURL, project, study.name+"-study", body, false)
			status := waitForFindingsRun(t, h, run, "succeeded")
			waitResearchRelease(t, h)
			if len(status.Attempts) != len(stages) || len(status.Outputs) != 2 || h.gateway.CompletedStages() != len(stages) || len(h.gateway.Failures()) > 0 {
				t.Fatalf("unexpected attempts=%d outputs=%d gateway=%v", len(status.Attempts), len(status.Outputs), h.gateway.Failures())
			}
			for i, stage := range stages {
				if status.Attempts[i].Stage != stage.name || status.Attempts[i].State != "succeeded" {
					t.Fatalf("step %d: %s, expected %s", i, status.Attempts[i].Stage, stage.name)
				}
			}
			target := h.baseURL + "/v1/runs/" + url.PathEscape(run) + "/outputs/"
			report, media := download(t, h.client, target+"report")
			if media != "text/markdown" || string(report) != study.report {
				t.Fatalf("incorrect review: %q %s", report, media)
			}
			notebook, media := download(t, h.client, target+"notebook")
			if media != "application/zip" {
				t.Fatal(media)
			}
			archive, err := zip.NewReader(bytes.NewReader(notebook), int64(len(notebook)))
			if err != nil {
				t.Fatal(err)
			}
			for _, entry := range archive.File {
				expected, ok := files[entry.Name]
				if !ok || !entry.Mode().IsRegular() {
					t.Fatalf("unexpected notebook file %q", entry.Name)
				}
				r, err := entry.Open()
				if err != nil {
					t.Fatal(err)
				}
				got, err := io.ReadAll(io.LimitReader(r, int64(len(expected)+1)))
				r.Close()
				if err != nil || string(got) != expected {
					t.Fatalf("changed file %q", entry.Name)
				}
				delete(files, entry.Name)
			}
			if len(files) != 0 {
				t.Fatal("lost notebook history")
			}
			if ids := podmanOwnedIDs(t, h.ctx, owner); len(ids) != 0 {
				t.Fatal("retained containers", ids)
			}
			if dirs, err := filepath.Glob(filepath.Join(filepath.Dir(h.configRoot), "workspace", "workspace-*")); err != nil || len(dirs) != 0 {
				t.Fatalf("retained workspace %v %v", dirs, err)
			}
		})
	}
}

func (s dataStudy) replies() ([]domainGatewayStage, map[string]string) {
	files := map[string]string{}
	call := func(tool string, args map[string]any) domainGatewayStep {
		return toolGatewayStep(tool, fixedArguments(args))
	}
	read := func(path string) domainGatewayStep { return call("read_file", map[string]any{"path": path}) }
	write := func(name, value string) domainGatewayStep {
		files[name] = value
		return call("write_file", map[string]any{"path": "notes/" + name, "content": value})
	}
	// Require a genuine read of the previous result before deciding what
	// to test or returning the review, even though the replies are scripted.
	afterRead := func(next domainGatewayStep, expected string) domainGatewayStep {
		next.validate = func(req map[string]any) error {
			reads := findingsToolResponses(req, "read_file")
			if len(reads) == 0 {
				return fmt.Errorf("no input read")
			}
			raw, _ := json.Marshal(reads[len(reads)-1])
			if !bytes.Contains(raw, []byte(expected)) {
				return fmt.Errorf("expected observation %q missing", expected)
			}
			return nil
		}
		return next
	}
	publish := call("write_directory_artifact", map[string]any{"name": "notebook", "source_path": "notes"})
	text := func(name, media, value string) domainGatewayStep {
		return call("write_text_artifact", map[string]any{"name": name, "media_type": media, "text": value})
	}
	var stages []domainGatewayStage
	add := func(name string, edit, canWriteText bool, steps ...domainGatewayStep) {
		menu := []string{"ls", "read_file", "grep", "exec_command", "write_directory_artifact"}
		if edit {
			menu = append(menu, "mkdir", "write_file", "edit")
		}
		if canWriteText {
			menu = append(menu, "write_text_artifact")
		}
		stages = append(stages, domainGatewayStage{name: name, tools: menu, steps: append(steps, finalGatewayStep("Saved.", nil))})
	}
	add("explore", true, false, read("data/"+s.file), afterRead(call("mkdir", map[string]any{"path": "notes"}), strings.Split(s.content, "\n")[0]), write("start.md", s.start), publish)
	previous := "start.md"
	for i, check := range s.tests {
		n := i + 1
		plan, script, result := fmt.Sprintf("plan-%d.md", n), fmt.Sprintf("test-%d.py", n), fmt.Sprintf("result-%d.md", n)
		add(fmt.Sprintf("r%d_plan", n), true, true, read("notes/"+previous), afterRead(write(plan, check.plan), files[previous]), publish, text("decision", "application/json", "{\"kind\":\"test\"}"))
		execute := call("exec_command", map[string]any{"command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B notes/" + script, "cwd": "", "timeout_seconds": 60})
		record := write(result, "Observed: "+check.answer)
		record.validate = func(req map[string]any) error {
			obs := findingsToolResponses(req, "exec_command")
			if len(obs) != 1 || obs[0]["exitCode"] != json.Number("0") || obs[0]["stdout"] != check.answer+"\n" {
				return fmt.Errorf("test %d did not produce the predicted fixture observation", n)
			}
			return nil
		}
		add(fmt.Sprintf("r%d_measure", n), true, false, read("notes/"+plan), afterRead(write(script, check.script), check.plan), execute, record, publish)
		previous = result
	}
	if s.name == "early" {
		add(fmt.Sprintf("r%d_plan", len(s.tests)+1), true, true, read("notes/"+previous), afterRead(publish, files[previous]), text("decision", "application/json", "{\"kind\":\"review\"}"))
	}
	turn := min(3, len(s.tests)+1)
	add(fmt.Sprintf("r%d_%s", turn, s.name), false, true, read("notes/"+previous), afterRead(read("data/"+s.file), files[previous]), afterRead(publish, strings.Split(s.content, "\n")[0]), text("report", "text/markdown", s.report))
	return stages, files
}
