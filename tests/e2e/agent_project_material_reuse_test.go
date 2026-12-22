//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"reflect"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestAgentProjectMaterialReuse(t *testing.T) {
	notes := handoffPath{Name: "notes", Writer: true, Snapshot: true}
	// Gate the first reader on a successful owner edit, after admission but
	// before any read. The second reader deliberately selects the new revision.
	edited := make(chan struct{})
	reader := func(wait bool) domainGatewayStage {
		first := agentRecall("private")
		first.validate = func(req map[string]any) error {
			if wait {
				select {
				case <-edited:
				case <-t.Context().Done():
					return t.Context().Err()
				}
			}
			for _, name := range []string{"private", "draft", "decoy", "manifest"} {
				if _, ok := stageArtifact(req, name); ok {
					return fmt.Errorf("unassigned %s crossed Runs", name)
				}
			}
			return nil
		}
		return domainGatewayStage{name: "reader", tools: []string{"read_artifact", "read_memory", "write_text_artifact"}, steps: []domainGatewayStep{
			first, agentRead("document"), agentRead("correction"), agentRead("snapshot"),
			toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
				if err := agentNoNotes(req); err != nil {
					return nil, err
				}
				data, err := assignedText(req, "document", "correction", "snapshot")
				if err != nil {
					return nil, err
				}
				var frozen struct {
					Notes []struct{ Name, Content string }
				}
				if json.Unmarshal([]byte(data["snapshot"]), &frozen) != nil || len(frozen.Notes) != 1 || frozen.Notes[0].Name != "selected" || frozen.Notes[0].Content != checkTime {
					return nil, fmt.Errorf("wrong approved note")
				}
				result, err := amendTimetable(data["document"], data["correction"])
				return agentText("report", result), err
			}), agentFinish("writer", "report"),
		}}
	}
	scripts := []domainGatewayStage{handoffWriter(false), handoffReader(notes, amendTimetable), reader(true), reader(false)}
	h := startFindingsHarnessWithBudget(t, scripts, false, 10*time.Minute, func(root string) {
		installHandoff(t, root, notes)
		agentFixture(t, root, "agent-memory/reader.yaml", "agent-templates/journal_reader.yaml", nil)
		for _, mode := range []string{"describe", "read"} {
			agentFixture(t, root, "agent-material-reuse/workflow.yaml.tmpl", "workflows/reuse_"+mode+".yaml", mode)
		}
	})
	project := createProjectResource(t, h.client, h.baseURL).ProjectID
	doc := func(name, value string) artifactRef { return agentSource(t, h, project, name, value) }
	upload := func(name string, body []byte) artifactRef {
		return uploadProjectScopeArtifact(t, h.client, h.baseURL, project, "approved", name, "application/json", body)
	}
	const original = "14 A\n16 B"
	change := doc("edit", "after 15 use B")
	doc("decoy", "after 15 use Z")
	runA := agentRun(t, h, project, "review", "handoff-notes@1", map[string]artifactRef{"source": doc("schedule", "14 A\n16 A"), "correction": change})
	a := waitForFindingsRun(t, h, runA, "succeeded")
	published := agentPublication(t, h, project, a, original)
	if len(a.Attempts) != 3 {
		t.Fatal("missing snapshot stage")
	}
	frozen := agentAccepted(t, a.Attempts[1], "snapshot")
	snapshot, _ := download(t, h.client, h.baseURL+"/v1/runs/"+runA+"/artifacts/frozen/notes?revision="+*frozen.Revision)
	// The owner approves only the frozen selection. The other note and
	// draft have no Project bindings.
	for _, path := range []string{"writer/draft", "frozen/notes"} {
		basicAuditRequest(t, h, http.MethodGet, "/v1/projects/"+project+"/artifacts/"+path+"/metadata", nil, "", 0, http.StatusNotFound)
	}
	approved := upload("context", snapshot)
	twin := doc("copy", original)
	describe := func(key string, correction artifactRef) (map[string]artifactRef, []byte) {
		selection := map[string]artifactRef{"document": twin, "correction": correction, "snapshot": approved}
		id := agentRun(t, h, project, "describe-"+key, "reuse-describe@1", selection)
		st := waitForFindingsRun(t, h, id, "succeeded")
		if len(st.Attempts) != 1 || st.Attempts[0].Metrics != nil || len(st.OutputPublications) != 0 {
			t.Fatal("manifest is private Server work")
		}
		data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/outputs/manifest")
		selection["document"] = published
		selection["manifest"] = upload("manifest-"+key, data)
		return selection, data
	}
	old, raw := describe("old", change)
	// The manifest covers an independently retained equal document. Tampering
	// with its length must fail before any Worker gets a turn.
	var object map[string]any
	if err := json.Unmarshal(raw, &object); err != nil {
		t.Fatal(err)
	}
	entries, _ := object["entries"].(map[string]any)
	entry, _ := entries["document"].(map[string]any)
	if len(entries) != 3 || entry["sizeBytes"] != float64(len(original)) {
		t.Fatal("invalid fixture manifest")
	}
	entry["sizeBytes"] = len(original) + 1
	invalid := maps.Clone(old)
	invalid["manifest"] = upload("changed", mustBasicJSON(t, object))
	reject := agentRun(t, h, project, "mismatch", "reuse-read@1", invalid)
	bad := waitForFindingsRun(t, h, reject, "failed")
	if len(bad.Attempts) != 1 || bad.Attempts[0].Stage != "exact" || len(bad.Outputs) != 0 {
		t.Fatal("invalid comparison advanced")
	}
	missing := maps.Clone(old)
	delete(missing, "correction")
	rejectSelection := func(key string, status int) {
		t.Helper()
		basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project+"/runs", map[string]any{"workflow": "reuse-read@1", "artifacts": missing}, key, 0, status)
	}
	rejectSelection("omitted", http.StatusBadRequest)
	missing["correction"] = artifactRef{Namespace: change.Namespace, Name: change.Name, Revision: published.Revision}
	rejectSelection("wrong-revision", http.StatusNotFound)
	runB := agentRun(t, h, project, "replay", "reuse-read@1", old)
	current, err := advanceAgentMaterial(h, project, change, "after 15 use C")
	close(edited)
	if err != nil {
		t.Fatal(err)
	}
	check := func(id, want string, selection map[string]artifactRef) {
		t.Helper()
		st := waitForFindingsRun(t, h, id, "succeeded")
		if len(st.Attempts) != 3 || len(st.OutputPublications) != 0 || len(st.Inputs) != len(selection) {
			t.Fatal("unexpected reuse stages, inputs or publications")
		}
		got, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/outputs/report")
		if string(got) != want {
			t.Fatal("wrong selected timetable")
		}
		verifyAgentSelection(t, h, st, selection)
	}
	check(runB, original, old)
	waitResearchRelease(t, h)
	req, err := http.NewRequestWithContext(h.ctx, http.MethodDelete, h.baseURL+"/v1/runs/"+runA, nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+publicToken)
	do(t, h.client, req, http.StatusNoContent).Body.Close()
	basicAuditRequest(t, h, http.MethodGet, "/v1/runs/"+runA, nil, "", 0, http.StatusNotFound)
	assertProjectArtifactBytes(t, h.client, h.baseURL, project, published, []byte(original), "text/plain")
	assertProjectArtifactBytes(t, h.client, h.baseURL, project, approved, snapshot, "application/json")
	newer, _ := describe("new", current)
	check(agentRun(t, h, project, "updated", "reuse-read@1", newer), "14 A\n16 C", newer)
	check(runB, original, old)
	if len(h.gateway.Failures()) > 0 || h.gateway.CompletedStages() != 4 {
		t.Fatal("unexpected Worker activity", h.gateway.Failures())
	}
}

func verifyAgentSelection(t *testing.T, h *findingsHarness, st runStatus, selection map[string]artifactRef) {
	t.Helper()
	base := h.baseURL + "/v1/runs/" + st.RunID
	var repeat struct {
		Draft struct {
			Inputs map[string]struct {
				Status, SourceScope string
				Artifact            artifactRef
				Metadata            struct {
					MediaType string
					Size      int64
				}
			}
		}
	}
	auditProgramGET(t, h.client, base+"/repeat-draft", &repeat)
	if len(repeat.Draft.Inputs) != len(selection) {
		t.Fatal("missing original selection")
	}
	for i, count := range []int{3, 1} {
		attempt := st.Attempts[i]
		ref := agentAccepted(t, attempt, "report")
		raw, _ := download(t, h.client, base+"/artifacts/"+ref.Namespace+"/"+ref.Name+"?revision="+*ref.Revision)
		var report struct {
			Status   string
			Compared map[string]contracts.ExactArtifact
		}
		if json.Unmarshal(raw, &report) != nil || report.Status != "matched" || len(report.Compared) != count || report.Compared["document"].Ref.Revision == nil {
			t.Fatal("wrong comparison", attempt.Stage)
		}
		for slot, exact := range report.Compared {
			local := st.Inputs[slot]
			if local.Namespace != "inputs" || local.Name != slot || local.Revision == nil || !exact.Ref.SameExact(contracts.ArtifactRef{Namespace: "inputs", Name: slot, Revision: local.Revision}) {
				t.Fatal("wrong local fork", slot)
			}
			data, media := download(t, h.client, base+"/artifacts/inputs/"+slot+"?revision="+*local.Revision)
			if exact.Verify(contracts.ExactContent(exact.Ref, media, data)) != nil {
				t.Fatal("invalid local descriptor", slot)
			}
			owner := repeat.Draft.Inputs[slot]
			if owner.Status != "available" || owner.SourceScope != "project" || !reflect.DeepEqual(owner.Artifact, selection[slot]) || owner.Metadata.MediaType != media || owner.Metadata.Size != int64(len(data)) {
				t.Fatal("wrong owner selection", slot)
			}
		}
	}
}
