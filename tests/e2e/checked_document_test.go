//go:build e2e

package e2e

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/contracts"
	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
)

func checkedDocumentStack(t *testing.T, files ...string) (*placementProcessHarness, string) {
	t.Helper()
	if os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Fatal("checked workflow gate requires PostgreSQL")
	}
	root := repoRoot(t)
	h := startPlacementStackWithConfiguration(t, func(target string) {
		for _, name := range files {
			data, err := os.ReadFile(filepath.Join(root, "configs", "workflows", name))
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(filepath.Join(target, "workflows", name), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	var project projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Checked documents", "description": "Structured review"}, http.StatusCreated, map[string]string{"Idempotency-Key": "checked-project"}), &project)
	return h, project.ProjectID
}

func TestCheckedDocumentWorkflows(t *testing.T) {
	h, projectID := checkedDocumentStack(t, "artifact_archive_v3.yaml", "document_merge_v4.yaml", "document_rebase_v3.yaml")
	upload := func(name, media, body string) artifactRef {
		t.Helper()
		return uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, projectID, "docs", name, media, []byte(body))
	}
	submit := func(key, workflow string, params map[string]string, inputs map[string]artifactRef) string {
		t.Helper()
		body, err := json.Marshal(map[string]any{"workflow": workflow, "parameters": params, "artifacts": inputs})
		if err != nil {
			t.Fatal(err)
		}
		return postProjectRun(t, h.operations.client, h.operations.baseURL, projectID, key, body, false)
	}
	read := func(id, path string, expected int) []byte {
		t.Helper()
		return h.operations.request(http.MethodGet, "/v1/runs/"+id+"/artifacts/"+path, nil, expected, nil)
	}
	fail := func(id, stage, code string, count int) {
		t.Helper()
		status := h.terminal(t, id, "failed")
		stages, err := h.store.ListStageExecutions(h.ctx, id)
		if err != nil || len(status.OutputPublications) != 0 || len(stages) != count || len(status.Attempts) != count || status.Attempts[count-1].Stage != stage {
			t.Fatalf("unexpected failure %v %+v", err, status.Attempts)
		}
		for _, s := range stages {
			if s.StageName == stage && s.Termination != nil && !s.Termination.Retryable && s.Termination.Code == code {
				return
			}
		}
		t.Fatalf("expected permanent %s at %s", code, stage)
	}
	const js = "application/json"
	const original = "{\n  \"x\": 1,\n  \"y\": 2,\n  \"z\": 3\n}\n"
	base := upload("shared", js, original)
	merge := func(id string, base, left, right artifactRef) string {
		return submit(id, "document-merge@4", map[string]string{}, map[string]artifactRef{"base": base, "left": left, "right": right})
	}
	// Each input is valid. Two independent key renames create a duplicate only in the merge.
	renameX := upload("rename-x", js, strings.Replace(original, "x", "new", 1))
	renameZ := upload("rename-z", js, strings.Replace(original, "z", "new", 1))
	bad := merge("duplicate", base, renameX, renameZ)
	fail(bad, "validate", "invalid_request", 2)
	if strings.Count(string(read(bad, "merge/document", 200)), `"new"`) != 2 {
		t.Fatal("expected a clean line merge with duplicate keys")
	}
	for _, path := range []string{"validate/report", "outputs/merged_document", "review/patch", "release/document"} {
		read(bad, path, 404)
	}
	conflict := merge("conflicting", base, renameX, upload("alternative", js, strings.Replace(original, "x", "other", 1)))
	fail(conflict, "merge", "conflict", 1)
	if !bytes.Contains(read(conflict, "merge/report", 200), []byte(`"status":"conflict"`)) {
		t.Fatal("lost conflict report")
	}
	read(conflict, "validate/report", 404)
	left := upload("left", js, strings.Replace(original, "1", "4", 1))
	right := upload("right", js, strings.Replace(original, "3", "5", 1))
	want := strings.NewReplacer("1", "4", "3", "5").Replace(original)
	checked := func(id, name, origin, want string) artifactRef {
		t.Helper()
		status := h.terminal(t, id, "succeeded")
		if len(status.Outputs) != 3 || len(status.OutputPublications) != 2 || len(status.Attempts) != 4 || status.Attempts[1].Stage != "validate" || status.Attempts[2].Stage != "review" || status.Attempts[3].Stage != "release" {
			t.Fatalf("unexpected pipeline %+v", status.Attempts)
		}
		var report struct {
			Status   string
			Document contracts.ExactArtifact
		}
		if err := json.Unmarshal(read(id, "validate/report", 200), &report); err != nil || report.Status != "valid" || report.Document.Ref.Namespace != origin || report.Document.Ref.Name != "document" || report.Document.Ref.Revision == nil || report.Document.Verify(contracts.ExactContent(report.Document.Ref, report.Document.MediaType, []byte(want))) != nil {
			t.Fatalf("wrong report %+v %v", report, err)
		}
		if string(read(id, "outputs/"+name, 200)) != want || string(read(id, origin+"/document", 200)) != want {
			t.Fatal("document changed on release")
		}
		return status.Outputs[name]
	}
	producer := merge("structured", base, left, right)
	out := checked(producer, "merged_document", "merge", want)
	rebased := submit("rebased", "document-rebase@3", map[string]string{"source_run": producer, "source_output": "merged_document", "source_revision": *out.Revision, "base_input": "base"}, map[string]artifactRef{"current": base})
	checked(rebased, "rebased_document", "rebase", want)
	h.operations.request(http.MethodDelete, "/v1/runs/"+producer, nil, http.StatusNoContent, nil)
	if string(read(rebased, "outputs/rebased_document", 200)) != want {
		t.Fatal("purging producer affected exact copy")
	}
	assertProjectArtifactBytes(t, h.operations.client, h.operations.baseURL, projectID, base, []byte(original), js)
	const yml = "application/yaml"
	yamlBase := upload("settings", yml, "a: 1\nb: 2\n")
	yamlResult := "a: 1\nb: 4\n"
	checked(merge("yaml", yamlBase, yamlBase, upload("settings-new", yml, yamlResult)), "merged_document", "merge", yamlResult)
	fail(merge("ambiguous", yamlBase, yamlBase, upload("settings-bad", yml, "a: &a 1\nb: *a\n")), "validate", "invalid_request", 2)

	files := map[string]string{"source": "source material", "document": "approved notes"}
	inputs := map[string]artifactRef{}
	selection := map[string]artifactops.Input{}
	for name, body := range files {
		inputs[name] = upload(name, "text/plain", body)
		rev := "external"
		selection[name] = artifactops.Input{Exact: contracts.ExactContent(contracts.ArtifactRef{Namespace: "inputs", Name: name, Revision: &rev}, "text/plain", []byte(body))}
	}
	manifest, err := artifactops.Manifest("external-run", selection)
	if err != nil {
		t.Fatal(err)
	}
	inputs["manifest"] = upload("manifest", js, string(manifest))
	archive := func(key string) string { return submit(key, "artifact-archive@3", map[string]string{}, inputs) }
	id := archive("archive")
	status := h.terminal(t, id, "succeeded")
	if len(status.OutputPublications) != 1 || len(status.Outputs) != 1 || len(status.Attempts) != 2 || !bytes.Contains(read(id, "verify/report", 200), []byte(`"status":"matched"`)) {
		t.Fatal("unexpected archive results")
	}
	raw := read(id, "outputs/archive", 200)
	zr, err := zip.NewReader(bytes.NewReader(raw), int64(len(raw)))
	if err != nil || len(zr.File) != 3 {
		t.Fatalf("invalid archive %v", err)
	}
	for k, body := range files {
		f, err := zr.Open("artifacts/" + k)
		if err != nil {
			t.Fatal(err)
		}
		b, err := io.ReadAll(io.LimitReader(f, int64(len(body)+1)))
		f.Close()
		if err != nil || string(b) != body {
			t.Fatalf("wrong %s %v", k, err)
		}
	}
	inputs["document"] = upload("changed", "text/plain", "approved notEs")
	mismatch := archive("mismatch")
	fail(mismatch, "verify", "invalid_request", 1)
	read(mismatch, "verify/report", 404)
	read(mismatch, "outputs/archive", 404)
	inputs["document"] = upload("original-document", "text/plain", files["document"])
	for _, kind := range []string{"missing", "extra", "media", "invalid-ref"} {
		entries := maps.Clone(selection)
		switch kind {
		case "missing":
			delete(entries, "source")
		case "extra":
			entries["extra"] = entries["source"]
		case "media", "invalid-ref":
			entry := entries["source"]
			if kind == "media" {
				entry.Exact.MediaType = "text/markdown"
			} else {
				entry.Exact.Ref.Revision = nil
			}
			entries["source"] = entry
		}
		data, err := artifactops.Manifest("external-run", entries)
		if err != nil {
			t.Fatal(err)
		}
		inputs["manifest"] = upload("manifest-"+kind, js, string(data))
		rejected := archive("reject-" + kind)
		fail(rejected, "verify", "invalid_request", 1)
		read(rejected, "outputs/archive", 404)
	}
}

func TestStructuredDocumentConsumer(t *testing.T) {
	h, projectID := checkedDocumentStack(t, "document_merge_json.yaml", "document_merge_v4.yaml", "document_apply.yaml")
	var definition publicapi.WorkflowResource
	h.decode(t, h.operations.request(http.MethodGet, "/v1/workflows/document-merge-json/versions/1", nil, http.StatusOK, nil), &definition)
	stage := definition.Stages["merge"]
	if stage.Operation == nil || !stage.Operation.Ref.Valid() || string(stage.Operation.Ref) != contracts.JSONMerge {
		t.Fatal("missing public JSON merge selector")
	}
	upload := func(name, body string) artifactRef {
		t.Helper()
		return uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, projectID, "docs", name, "application/json", []byte(body))
	}
	submit := func(key, workflow string, arguments map[string]string, inputs map[string]artifactRef) string {
		t.Helper()
		raw, err := json.Marshal(map[string]any{"workflow": workflow, "parameters": arguments, "artifacts": inputs})
		if err != nil {
			t.Fatal(err)
		}
		return postProjectRun(t, h.operations.client, h.operations.baseURL, projectID, key, raw, false)
	}
	failure := func(id, code string) {
		t.Helper()
		status := h.terminal(t, id, "failed")
		stages, err := h.store.ListStageExecutions(h.ctx, id)
		if err != nil || len(stages) != 1 || stages[0].Termination == nil || stages[0].Termination.Retryable || stages[0].Termination.Code != code || len(status.OutputPublications) != 0 || len(status.Outputs) != 0 {
			t.Fatalf("expected permanent %s without outputs: %+v %v", code, status.Attempts, err)
		}
	}
	const current = `{"name":"B","count":1}`
	const want = `{"count":2,"name":"B"}` + "\n"
	base := upload("base", `{"name":"A","count":1}`)
	left := upload("shared", current)
	right := upload("proposal", `{"name":"A","count":2}`)
	merge := func(id, workflow string, proposal artifactRef) string {
		t.Helper()
		return submit(id, workflow, map[string]string{}, map[string]artifactRef{"base": base, "left": left, "right": proposal})
	}
	const workflow = "document-merge-json@1"
	// The same exact inputs conflict as lines and merge as independent fields.
	failure(merge("line", "document-merge@4", right), "conflict")
	id := merge("fields", workflow, right)
	result := h.terminal(t, id, "succeeded")
	if len(result.Attempts) != 3 || result.Attempts[1].Stage != "review" || result.Attempts[2].Stage != "release" || len(result.Outputs) != 2 || len(result.OutputPublications) != 2 {
		t.Fatalf("wrong result %+v", result.Attempts)
	}
	output := func(id, name string) string {
		t.Helper()
		return string(h.operations.request(http.MethodGet, "/v1/runs/"+id+"/artifacts/outputs/"+name, nil, http.StatusOK, nil))
	}
	patch := output(id, "merge_patch")
	if output(id, "merged_document") != want || !strings.Contains(patch, "-"+current) || !strings.Contains(patch, "+"+want) {
		t.Fatalf("invalid result or patch %q", patch)
	}
	bad := merge("field-conflict", workflow, upload("another-name", `{"name":"C","count":1}`))
	failure(bad, "conflict")
	h.operations.request(http.MethodGet, "/v1/runs/"+bad+"/artifacts/merge/document", nil, http.StatusNotFound, nil)
	failure(merge("malformed", workflow, upload("bad", `{"count":2,"count":3}`)), "invalid_request")
	shared := func() string {
		return string(h.operations.request(http.MethodGet, "/v1/projects/"+projectID+"/artifacts/docs/shared", nil, http.StatusOK, nil))
	}
	if shared() != current {
		t.Fatal("review changed the selected Project head")
	}
	revision := result.Outputs["merged_document"].Revision
	if revision == nil {
		t.Fatal("missing exact output revision")
	}
	apply := func(key string) string {
		return submit(key, "document-apply@1", map[string]string{"source_run": id, "source_output": "merged_document", "source_revision": *revision, "base_input": "left"}, map[string]artifactRef{"current": left})
	}
	adopted := apply("explicit-adoption")
	h.terminal(t, adopted, "succeeded")
	if shared() != want {
		t.Fatal("wrong accepted document")
	}
	failure(apply("stale-head"), "conflict")
	if shared() != want {
		t.Fatal("stale adoption replaced the accepted document")
	}
}

func TestMaterialSelectionConsumer(t *testing.T) {
	h, project := checkedDocumentStack(t, "document_compose_materials.yaml")
	var definition publicapi.WorkflowResource
	h.decode(t, h.operations.request(http.MethodGet, "/v1/workflows/document-compose-materials/versions/1", nil, http.StatusOK, nil), &definition)
	if op := definition.Stages["transform"].Operation; op == nil || !op.Ref.Valid() || string(op.Ref) != contracts.DocumentComposeMaterials {
		t.Fatal("missing selection composer")
	}
	upload := func(name, media, body string) contracts.MaterialDescriptor {
		t.Helper()
		ref := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project, "docs", name, media, []byte(body))
		exact := contracts.ExactContent(contracts.ArtifactRef{Namespace: ref.Namespace, Name: ref.Name, Revision: ref.Revision}, media, []byte(body))
		return contracts.MaterialDescriptor{ScopeKind: "project", ScopeID: project, Ref: exact.Ref, Digest: exact.Digest, MediaType: media, SizeBytes: exact.SizeBytes}
	}
	first := upload("a", "text/markdown", "Alpha")
	last := upload("z", "text/markdown", "Omega")
	other := upload("b.md", "text/plain", "SKIP")
	same := upload("c", "text/markdown", "Alpha")
	request := func(key string, members ...contracts.MaterialDescriptor) []byte {
		t.Helper()
		raw := mustBasicJSON(t, contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: members})
		selection := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project, "selections", key, "application/json", raw)
		return mustBasicJSON(t, map[string]any{"workflow": "document-compose-materials@1", "artifacts": map[string]artifactRef{"materials": selection}})
	}
	run := func(key string, members ...contracts.MaterialDescriptor) string {
		t.Helper()
		return postProjectRun(t, h.operations.client, h.operations.baseURL, project, key, request(key, members...), false)
	}
	var previous string
	for key, members := range map[string][]contracts.MaterialDescriptor{
		"all":       {last, first, other, same, last},
		"reordered": {other, same, first, last},
	} {
		id := run(key, members...)
		status := h.terminal(t, id, "succeeded")
		if len(status.Outputs) != 1 || len(status.OutputPublications) != 1 {
			t.Fatal(status.Outputs)
		}
		text := string(h.operations.request(http.MethodGet, "/v1/runs/"+id+"/artifacts/outputs/document", nil, http.StatusOK, nil))
		if strings.Count(text, "Alpha") != 2 || strings.Count(text, "Omega") != 1 || strings.Contains(text, "SKIP") || strings.Contains(text, "b.md") || strings.Index(text, "docs/a") >= strings.Index(text, "docs/c") || strings.Index(text, "docs/c") >= strings.Index(text, "docs/z") {
			t.Fatal(text)
		}
		for _, m := range []contracts.MaterialDescriptor{first, same, last} {
			if !strings.Contains(text, *m.Ref.Revision) || !strings.Contains(text, m.Digest) {
				t.Fatal("missing exact source", text)
			}
		}
		if previous != "" && previous != text {
			t.Fatal("input order affected assembly")
		}
		previous = text
	}
	id := run("empty", other)
	status := h.terminal(t, id, "failed")
	stages, err := h.store.ListStageExecutions(h.ctx, id)
	if err != nil || len(stages) != 1 || stages[0].Termination == nil || stages[0].Termination.Code != "invalid_request" || stages[0].Termination.Retryable || len(status.Outputs) != 0 || len(status.OutputPublications) != 0 {
		t.Fatal("empty selection must fail without output", err)
	}
	reject := func(key string, members ...contracts.MaterialDescriptor) {
		t.Helper()
		var body map[string]any
		if err := json.Unmarshal(request(key, members...), &body); err != nil {
			t.Fatal(err)
		}
		var result struct {
			Code      string
			Retryable bool
		}
		h.decode(t, h.operations.request(http.MethodPost, "/v1/projects/"+project+"/runs", body, http.StatusBadRequest, map[string]string{"Idempotency-Key": key}), &result)
		if result.Code != "invalid_request" || result.Retryable {
			t.Fatalf("expected permanent rejection: %+v", result)
		}
	}
	// An excluded member must pass the same admission checks as a selected one.
	other.Digest = first.Digest
	reject("forged", first, other)
	var many []contracts.MaterialDescriptor
	for i := range contracts.MaxSelectedMaterials {
		many = append(many, upload(fmt.Sprintf("chapter-%02d", i), "text/markdown", "Same content."))
	}
	id = run("at-limit", many...)
	h.terminal(t, id, "succeeded")
	text := string(h.operations.request(http.MethodGet, "/v1/runs/"+id+"/artifacts/outputs/document", nil, http.StatusOK, nil))
	if strings.Count(text, "Same content.") != len(many) || !strings.Contains(text, "## part-32") {
		t.Fatal("truncated selection")
	}
	reject("over-limit", append(many, first)...)
}
