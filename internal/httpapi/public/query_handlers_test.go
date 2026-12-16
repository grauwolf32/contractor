package public

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/artifactstest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestWorkflowQueriesArePaginated(t *testing.T) {
	fixture := newHandlerFixtureWithConfig(t, publicCatalogFixture)

	first := serveQuery(t, fixture.handler, "/v1/workflows?limit=1")
	if first.Code != http.StatusOK {
		t.Fatalf("first Workflow page = %d: %s", first.Code, first.Body.String())
	}
	var page workflowPageResponse
	decodeQueryResponse(t, first, &page)
	if len(page.Items) != 1 || !page.Page.HasMore || page.Page.NextCursor == nil {
		t.Fatalf("first Workflow page = %+v", page)
	}
	second := serveQuery(
		t, fixture.handler, "/v1/workflows?limit=1&cursor="+url.QueryEscape(*page.Page.NextCursor),
	)
	if second.Code != http.StatusOK {
		t.Fatalf("second Workflow page = %d: %s", second.Code, second.Body.String())
	}
	var next workflowPageResponse
	decodeQueryResponse(t, second, &next)
	if len(next.Items) != 1 || next.Items[0].Ref == page.Items[0].Ref {
		t.Fatalf("second Workflow page = %+v", next)
	}
}

func TestWorkflowQueriesRejectInvalidParameters(t *testing.T) {
	fixture := newHandlerFixtureWithConfig(t, publicCatalogFixture)
	first := serveQuery(t, fixture.handler, "/v1/workflows?limit=1")
	if first.Code != http.StatusOK {
		t.Fatalf("Workflow cursor fixture = %d: %s", first.Code, first.Body.String())
	}
	var page workflowPageResponse
	decodeQueryResponse(t, first, &page)
	if page.Page.NextCursor == nil {
		t.Fatalf("Workflow cursor fixture has no next cursor: %+v", page)
	}

	for _, target := range []string{
		"/v1/workflows?limit=201",
		"/v1/workflows?unknown=true",
		"/v1/workflows?cursor=" + url.QueryEscape(tamperCursor(*page.Page.NextCursor)),
	} {
		response := serveQuery(t, fixture.handler, target)
		if response.Code != http.StatusBadRequest {
			t.Errorf("invalid Workflow query %q = %d: %s", target, response.Code, response.Body.String())
		}
	}
}

func TestWorkflowDetailProjectsSafeOpenAPIFields(t *testing.T) {
	fixture := newHandlerFixtureWithConfig(t, publicCatalogFixture)
	resolvedWorkflow := catalogWorkflow(t, "openapi-from-workspace@7")
	detail := serveQuery(t, fixture.handler, workflowDetailTarget(resolvedWorkflow))
	if detail.Code != http.StatusOK {
		t.Fatalf("Workflow detail = %d: %s", detail.Code, detail.Body.String())
	}
	var workflow workflowResourceResponse
	decodeQueryResponse(t, detail, &workflow)
	stage := workflow.Stages["openapi_build"]
	if stage.Objective == "" || stage.Session != contracts.WorkerSessionIsolated ||
		stage.Instructions.Ref != "instructions/openapi-build-planner.md" ||
		stage.Instructions.Digest == "" || stage.Agents["builder"].Template.TemplateID != "workspace_openapi_builder" ||
		stage.Agents["builder"].Skills == nil ||
		stage.ExecutionConfig.Agents["builder"].Origins.LLMGateway == "" {
		t.Fatalf("safe Workflow projection = %+v", stage)
	}
	if selection := stage.Agents["builder"].ContextManagement; selection.Strategy != contracts.ContextStrategyTemplate ||
		selection.Instructions != nil || selection.IncludeReasoning != nil {
		t.Fatalf("template@1 Workflow projection = %+v", selection)
	}
	if !workflow.Outputs["openapi"].Primary || workflow.Outputs["openapi_validation_report"].Primary ||
		workflow.Inputs["source"].Primary {
		t.Fatalf("Workflow primary output projection = %+v", workflow.Outputs)
	}
	unsafeText := resolvedWorkflow.Stages["openapi_build"].Instructions.Text
	if strings.Contains(detail.Body.String(), unsafeText) || strings.Contains(detail.Body.String(), "llmGatewayUrl") ||
		strings.Contains(detail.Body.String(), "http://") {
		t.Fatalf("Workflow detail leaked instruction text or endpoint: %s", detail.Body.String())
	}
}

func TestWorkflowContextManagementProjectionIsReferenceOnly(t *testing.T) {
	const secretText = "compactor instruction text must not be projected"
	compaction := &contracts.WorkerCompaction{
		Instructions:       contracts.ResolvedInstructions{Ref: "instructions/worker-compaction.md", Digest: "sha256:" + strings.Repeat("b", 64), Text: secretText},
		IncludeReasoning:   false,
		ContextWindowRatio: 0.75,
		KeepRecentGroups:   4,
		MaxCompactions:     8,
	}
	encoded, err := json.Marshal(newWorkflowContextManagementResponse(
		contracts.WorkerContextManagement{Strategy: contracts.ContextStrategyCompact, WorkerCompaction: compaction}))
	if err != nil {
		t.Fatal(err)
	}
	want := `{"strategy":"compact@1","instructions":{"ref":"instructions/worker-compaction.md","digest":"sha256:` + strings.Repeat("b", 64) +
		`"},"includeReasoning":false,"contextWindowRatio":0.75,"keepRecentGroups":4,"maxCompactions":8}`
	if string(encoded) != want || strings.Contains(string(encoded), secretText) {
		t.Fatalf("compact@1 projection = %s", encoded)
	}
	template, err := json.Marshal(newWorkflowContextManagementResponse(
		contracts.WorkerContextManagement{Strategy: contracts.ContextStrategyTemplate}))
	if err != nil || string(template) != `{"strategy":"template@1"}` {
		t.Fatalf("template@1 projection = %s, %v", template, err)
	}
}

func TestWorkflowDetailProjectsSafeSkillRequirements(t *testing.T) {
	fixture := newHandlerFixtureWithConfig(t, publicCatalogFixture)
	resolvedWorkflow := catalogWorkflow(t, "likec4-from-workspace@7")
	skillDetail := serveQuery(t, fixture.handler, workflowDetailTarget(resolvedWorkflow))
	if skillDetail.Code != http.StatusOK {
		t.Fatalf("Skill Workflow detail = %d: %s", skillDetail.Code, skillDetail.Body.String())
	}
	var skillWorkflow workflowResourceResponse
	decodeQueryResponse(t, skillDetail, &skillWorkflow)
	skills := skillWorkflow.Stages["likec4_build"].Agents["builder"].Skills
	if len(skills) != 1 || skills[0].Namespace != contracts.AgentSkillNamespace ||
		skills[0].Name != "likec4" || skills[0].Revision != nil {
		t.Fatalf("safe Workflow Skill requirements = %+v", skills)
	}
}

// publicCatalogFixture is a frozen catalog with real Workflow closures for
// projection, Repeat, Audit and Eval tests; expectations come from its files.
const publicCatalogFixture = "testdata/catalog"

func catalogWorkflow(t *testing.T, selector string) resolved.ResolvedWorkflow {
	t.Helper()
	snapshot, _, err := configload.LoadUnionReadOnly(publicCatalogFixture, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := snapshot.Workflow(selector)
	if err != nil {
		t.Fatal(err)
	}
	return workflow
}

func workflowDetailTarget(workflow resolved.ResolvedWorkflow) string {
	return "/v1/workflows/" + url.PathEscape(workflow.Ref.Name) +
		"/versions/" + url.PathEscape(workflow.Ref.Version)
}

func TestRunListCursorFilterAndOwnership(t *testing.T) {
	fixture := newHandlerFixture(t)
	base := time.Date(2026, 8, 30, 12, 0, 0, 0, time.UTC)
	fixture.runs.runs["run-old"] = queryRun("run-old", "user-1", runstore.RunSucceeded, base)
	fixture.runs.runs["run-new"] = queryRun("run-new", "user-1", runstore.RunRunning, base.Add(time.Minute))
	fixture.runs.runs["run-foreign"] = queryRun("run-foreign", "user-2", runstore.RunFailed, base.Add(2*time.Minute))
	old := fixture.runs.runs["run-old"]
	old.MetadataLabels = runstore.RunMetadataLabels{
		"purpose": "eval", "eval.id": "eval_01", "eval.leg": "a", "eval.note": "left=right", "debug": "",
	}
	fixture.runs.runs["run-old"] = old
	newest := fixture.runs.runs["run-new"]
	newest.MetadataLabels = runstore.RunMetadataLabels{"purpose": "eval", "eval.id": "eval_01", "eval.leg": "b"}
	fixture.runs.runs["run-new"] = newest
	foreign := fixture.runs.runs["run-foreign"]
	foreign.MetadataLabels = runstore.RunMetadataLabels{"purpose": "eval", "eval.id": "eval_01", "eval.leg": "a"}
	fixture.runs.runs["run-foreign"] = foreign

	first := serveQuery(t, fixture.handler, "/v1/runs?limit=1")
	var page runPageResponse
	decodeQueryResponse(t, first, &page)
	if first.Code != http.StatusOK || len(page.Items) != 1 || page.Items[0].RunID != "run-new" ||
		!page.Page.HasMore || page.Page.NextCursor == nil {
		t.Fatalf("first Run page = status %d, %+v", first.Code, page)
	}
	second := serveQuery(t, fixture.handler, "/v1/runs?limit=1&cursor="+url.QueryEscape(*page.Page.NextCursor))
	var next runPageResponse
	decodeQueryResponse(t, second, &next)
	if second.Code != http.StatusOK || len(next.Items) != 1 || next.Items[0].RunID != "run-old" || next.Page.HasMore {
		t.Fatalf("second Run page = status %d, %+v", second.Code, next)
	}

	filtered := serveQuery(t, fixture.handler, "/v1/runs?state=succeeded")
	var filteredPage runPageResponse
	decodeQueryResponse(t, filtered, &filteredPage)
	if filtered.Code != http.StatusOK || len(filteredPage.Items) != 1 || filteredPage.Items[0].RunID != "run-old" {
		t.Fatalf("filtered Run page = status %d, %+v", filtered.Code, filteredPage)
	}
	terminal := serveQuery(t, fixture.handler, "/v1/runs?lifecycle=terminal")
	var terminalPage runPageResponse
	decodeQueryResponse(t, terminal, &terminalPage)
	if terminal.Code != http.StatusOK || len(terminalPage.Items) != 1 ||
		terminalPage.Items[0].RunID != "run-old" || !terminalPage.Items[0].Deletable {
		t.Fatalf("terminal Run page = status %d, %+v", terminal.Code, terminalPage)
	}
	active := serveQuery(t, fixture.handler, "/v1/runs?lifecycle=active")
	var activePage runPageResponse
	decodeQueryResponse(t, active, &activePage)
	if active.Code != http.StatusOK || len(activePage.Items) != 1 ||
		activePage.Items[0].RunID != "run-new" || activePage.Items[0].Deletable {
		t.Fatalf("active Run page = status %d, %+v", active.Code, activePage)
	}
	intersection := serveQuery(t, fixture.handler, "/v1/runs?lifecycle=terminal&state=running")
	var intersectionPage runPageResponse
	decodeQueryResponse(t, intersection, &intersectionPage)
	if intersection.Code != http.StatusOK || len(intersectionPage.Items) != 0 || intersectionPage.Page.HasMore {
		t.Fatalf("contradictory lifecycle and state page = status %d, %+v", intersection.Code, intersectionPage)
	}
	evalQuery := url.Values{"label": {"purpose=eval", "eval.id=eval_01"}, "limit": {"1"}}
	evalFirst := serveQuery(t, fixture.handler, "/v1/runs?"+evalQuery.Encode())
	var evalPage runPageResponse
	decodeQueryResponse(t, evalFirst, &evalPage)
	if evalFirst.Code != http.StatusOK || len(evalPage.Items) != 1 ||
		evalPage.Items[0].RunID != "run-new" || evalPage.Items[0].Labels["eval.leg"] != "b" ||
		!evalPage.Page.HasMore || evalPage.Page.NextCursor == nil {
		t.Fatalf("first exact-label Run page = status %d, %+v", evalFirst.Code, evalPage)
	}
	evalNextQuery := url.Values{
		"label":  {"eval.id=eval_01", "purpose=eval", "purpose=eval"},
		"limit":  {"1"},
		"cursor": {*evalPage.Page.NextCursor},
	}
	evalSecond := serveQuery(t, fixture.handler, "/v1/runs?"+evalNextQuery.Encode())
	var evalNext runPageResponse
	decodeQueryResponse(t, evalSecond, &evalNext)
	if evalSecond.Code != http.StatusOK || len(evalNext.Items) != 1 ||
		evalNext.Items[0].RunID != "run-old" || evalNext.Page.HasMore {
		t.Fatalf("second exact-label Run page = status %d, %+v", evalSecond.Code, evalNext)
	}
	legQuery := url.Values{"label": {"eval.id=eval_01", "eval.leg=a"}}
	leg := serveQuery(t, fixture.handler, "/v1/runs?"+legQuery.Encode())
	var legPage runPageResponse
	decodeQueryResponse(t, leg, &legPage)
	if leg.Code != http.StatusOK || len(legPage.Items) != 1 || legPage.Items[0].RunID != "run-old" {
		t.Fatalf("exact leg Run page = status %d, %+v", leg.Code, legPage)
	}
	equalsQuery := url.Values{"label": {"eval.note=left=right"}}
	equals := serveQuery(t, fixture.handler, "/v1/runs?"+equalsQuery.Encode())
	var equalsPage runPageResponse
	decodeQueryResponse(t, equals, &equalsPage)
	if equals.Code != http.StatusOK || len(equalsPage.Items) != 1 || equalsPage.Items[0].RunID != "run-old" {
		t.Fatalf("selector value containing equals = status %d, %+v", equals.Code, equalsPage)
	}
	keyOnly := serveQuery(t, fixture.handler, "/v1/runs?label=debug%3D")
	var keyOnlyPage runPageResponse
	decodeQueryResponse(t, keyOnly, &keyOnlyPage)
	if keyOnly.Code != http.StatusOK || len(keyOnlyPage.Items) != 1 || keyOnlyPage.Items[0].RunID != "run-old" {
		t.Fatalf("key-only selector must not match absent keys: status %d, %+v", keyOnly.Code, keyOnlyPage)
	}
	contradictionQuery := url.Values{"label": {"eval.leg=a", "eval.leg=b"}}
	contradiction := serveQuery(t, fixture.handler, "/v1/runs?"+contradictionQuery.Encode())
	var empty runPageResponse
	decodeQueryResponse(t, contradiction, &empty)
	if contradiction.Code != http.StatusOK || len(empty.Items) != 0 || empty.Page.HasMore {
		t.Fatalf("contradictory Run label page = status %d, %+v", contradiction.Code, empty)
	}
	mismatchedCursor := serveQuery(
		t, fixture.handler, "/v1/runs?cursor="+url.QueryEscape(*evalPage.Page.NextCursor),
	)
	if mismatchedCursor.Code != http.StatusBadRequest {
		t.Fatalf("label-filter cursor reuse = %d: %s", mismatchedCursor.Code, mismatchedCursor.Body.String())
	}
	overLimit := "/v1/runs?" + strings.TrimPrefix(
		strings.Repeat("&label=purpose%3Deval", runstore.MaxRunMetadataLabels+1), "&",
	)
	for _, target := range []string{
		"/v1/runs?state=unknown",
		"/v1/runs?lifecycle=unknown",
		"/v1/runs?lifecycle=terminal&cursor=" + url.QueryEscape(*page.Page.NextCursor),
		"/v1/runs?state=running&cursor=" + url.QueryEscape(*page.Page.NextCursor),
		"/v1/runs?cursor=" + url.QueryEscape(tamperCursor(*page.Page.NextCursor)),
		"/v1/runs?ownerId=user-2",
		"/v1/runs?label=missing-equals",
		"/v1/runs?label=%3Dvalue",
		"/v1/runs?label=Upper%3Dvalue",
		"/v1/runs?label=contractor.internal%3Dvalue",
		"/v1/runs?label=purpose%3Dbefore%00after",
		overLimit,
	} {
		response := serveQuery(t, fixture.handler, target)
		if response.Code != http.StatusBadRequest {
			t.Errorf("invalid Run query %q = %d: %s", target, response.Code, response.Body.String())
		}
	}
}

func TestRunQueueIsOwnedStableFilteredAndDropsTerminalRuns(t *testing.T) {
	fixture := newHandlerFixture(t)
	base := time.Date(2026, 9, 5, 8, 0, 0, 0, time.UTC)
	for index, item := range []struct {
		id   string
		kind projectstore.Kind
		name string
	}{
		{id: "project-queue", kind: projectstore.KindProject, name: "Payment service"},
		{id: "evaluation-queue", kind: projectstore.KindEvaluation, name: "OpenAPI eval"},
	} {
		if _, _, err := fixture.projects.Create(t.Context(), projectstore.CreateParams{
			ProjectID: item.id, OwnerID: "user-1", Kind: item.kind, Name: item.name,
			IdempotencyKey: "create-" + item.id,
			RequestDigest:  fmt.Sprintf("sha256:%064x", index+1),
		}); err != nil {
			t.Fatal(err)
		}
	}
	projectID, evaluationID := "project-queue", "evaluation-queue"
	standalone := queryRun("run-standalone", "user-1", runstore.RunRunning, base)
	standalone.AwaitingInput = true
	projectRun := queryRun("run-project", "user-1", runstore.RunInitializing, base.Add(time.Minute))
	projectRun.ProjectID = &projectID
	projectRun.MetadataLabels = runstore.RunMetadataLabels{"purpose": "manual"}
	evaluationRun := queryRun("run-evaluation", "user-1", runstore.RunCancelling, base.Add(2*time.Minute))
	evaluationRun.ProjectID = &evaluationID
	evaluationRun.MetadataLabels = runstore.RunMetadataLabels{"purpose": "eval", "eval.id": "eval-1"}
	fixture.runs.runs[standalone.RunID] = standalone
	fixture.runs.runs[projectRun.RunID] = projectRun
	fixture.runs.runs[evaluationRun.RunID] = evaluationRun
	fixture.runs.runs["run-terminal"] = queryRun(
		"run-terminal", "user-1", runstore.RunSucceeded, base.Add(3*time.Minute),
	)
	fixture.runs.runs["run-foreign"] = queryRun(
		"run-foreign", "user-2", runstore.RunRunning, base.Add(4*time.Minute),
	)
	fixture.runs.eventCursors[projectRun.RunID] = runstore.WorkflowRunEventCursor{
		Generation: "events-project", Sequence: 7,
	}

	first := serveQuery(t, fixture.handler, "/v1/queue?limit=2")
	var page queuePageResponse
	decodeQueryResponse(t, first, &page)
	if first.Code != http.StatusOK || len(page.Items) != 2 ||
		page.Items[0].RunID != standalone.RunID || page.Items[0].Project != nil ||
		page.Items[1].RunID != projectRun.RunID || page.Items[1].Project == nil ||
		page.Items[1].Project.Name != "Payment service" ||
		page.Items[1].EventCursor.Sequence != "7" || !page.Page.HasMore || page.Page.NextCursor == nil {
		t.Fatalf("first Queue page = status %d, %+v", first.Code, page)
	}
	if strings.Contains(first.Body.String(), "position") || strings.Contains(first.Body.String(), "owner") {
		t.Fatalf("Queue response exposed unsupported or owner data: %s", first.Body.String())
	}
	second := serveQuery(
		t, fixture.handler, "/v1/queue?limit=2&cursor="+url.QueryEscape(*page.Page.NextCursor),
	)
	var next queuePageResponse
	decodeQueryResponse(t, second, &next)
	if second.Code != http.StatusOK || len(next.Items) != 1 ||
		next.Items[0].RunID != evaluationRun.RunID || next.Items[0].Project == nil ||
		next.Items[0].Project.Kind != projectstore.KindEvaluation || next.Page.HasMore {
		t.Fatalf("second Queue page = status %d, %+v", second.Code, next)
	}

	for target, wantRun := range map[string]string{
		"/v1/queue?awaiting_input=true":   standalone.RunID,
		"/v1/queue?state=running":         standalone.RunID,
		"/v1/queue?membership=standalone": standalone.RunID,
		"/v1/queue?membership=project":    projectRun.RunID,
		"/v1/queue?membership=evaluation": evaluationRun.RunID,
	} {
		response := serveQuery(t, fixture.handler, target)
		var filtered queuePageResponse
		decodeQueryResponse(t, response, &filtered)
		if response.Code != http.StatusOK || len(filtered.Items) != 1 || filtered.Items[0].RunID != wantRun {
			t.Errorf("filtered Queue %q = status %d, %+v", target, response.Code, filtered)
		}
	}

	if !page.Items[0].AwaitingInput || page.Items[0].InputExpiresAt == nil || page.Items[1].InputExpiresAt != nil {
		t.Fatal("missing or misplaced owner deadline")
	}
	projectRun.State = runstore.RunSucceeded
	fixture.runs.runs[projectRun.RunID] = projectRun
	disappeared := serveQuery(t, fixture.handler, "/v1/queue?membership=project")
	var empty queuePageResponse
	decodeQueryResponse(t, disappeared, &empty)
	if disappeared.Code != http.StatusOK || len(empty.Items) != 0 {
		t.Fatalf("terminal Queue projection = status %d, %+v", disappeared.Code, empty)
	}

	for _, target := range []string{
		"/v1/queue?awaiting_input=true&cursor=" + url.QueryEscape(*page.Page.NextCursor),
		"/v1/queue?awaiting_input=false",
		"/v1/queue?awaiting_input=true&awaiting_input=true",
		"/v1/queue?state=succeeded",
		"/v1/queue?membership=unknown",
		"/v1/queue?ownerId=user-2",
		"/v1/queue?membership=project&cursor=" + url.QueryEscape(*page.Page.NextCursor),
		"/v1/queue?cursor=" + url.QueryEscape(tamperCursor(*page.Page.NextCursor)),
	} {
		response := serveQuery(t, fixture.handler, target)
		if response.Code != http.StatusBadRequest {
			t.Errorf("invalid Queue query %q = %d: %s", target, response.Code, response.Body.String())
		}
	}
}

func TestOwnerQueueControlIsDurableCASAndIdempotent(t *testing.T) {
	fixture := newHandlerFixture(t)

	initial := serveQuery(t, fixture.handler, "/v1/queue/control")
	var initialControl ownerQueueControlResponse
	decodeQueryResponse(t, initial, &initialControl)
	if initial.Code != http.StatusOK || initial.Header().Get("ETag") != `"0"` ||
		initialControl.Paused || initialControl.Revision != "0" || initialControl.UpdatedAt != nil {
		t.Fatalf("initial Queue control = status %d headers=%v body=%+v", initial.Code, initial.Header(), initialControl)
	}

	put := func(body, ifMatch string) *httptest.ResponseRecorder {
		t.Helper()
		request := authenticatedRequest(
			http.MethodPut, "/v1/queue/control", bytes.NewReader([]byte(body)),
		)
		request.Header.Set("Content-Type", "application/json")
		if ifMatch != "" {
			request.Header.Set("If-Match", ifMatch)
		}
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, request)
		return response
	}

	paused := put(`{"paused":true}`, `"0"`)
	var pausedControl ownerQueueControlResponse
	decodeQueryResponse(t, paused, &pausedControl)
	if paused.Code != http.StatusOK || paused.Header().Get("ETag") != `"1"` ||
		!pausedControl.Paused || pausedControl.Revision != "1" || pausedControl.UpdatedAt == nil {
		t.Fatalf("paused Queue control = status %d headers=%v body=%+v", paused.Code, paused.Header(), pausedControl)
	}
	repeated := put(`{"paused":true}`, `"1"`)
	var repeatedControl ownerQueueControlResponse
	decodeQueryResponse(t, repeated, &repeatedControl)
	if repeated.Code != http.StatusOK || repeated.Header().Get("ETag") != `"1"` ||
		!repeatedControl.Paused || repeatedControl.Revision != "1" ||
		!repeatedControl.UpdatedAt.Equal(*pausedControl.UpdatedAt) {
		t.Fatalf("repeated Queue pause = status %d headers=%v body=%+v", repeated.Code, repeated.Header(), repeatedControl)
	}
	stale := put(`{"paused":false}`, `"0"`)
	if stale.Code != http.StatusPreconditionFailed {
		t.Fatalf("stale Queue resume = %d: %s", stale.Code, stale.Body.String())
	}
	resumed := put(`{"paused":false}`, `"1"`)
	var resumedControl ownerQueueControlResponse
	decodeQueryResponse(t, resumed, &resumedControl)
	if resumed.Code != http.StatusOK || resumed.Header().Get("ETag") != `"2"` ||
		resumedControl.Paused || resumedControl.Revision != "2" || resumedControl.UpdatedAt == nil ||
		!resumedControl.UpdatedAt.After(*pausedControl.UpdatedAt) || fixture.notifier.calls != 3 {
		t.Fatalf("resumed Queue control = status %d headers=%v body=%+v wakes=%d",
			resumed.Code, resumed.Header(), resumedControl, fixture.notifier.calls)
	}

	for _, invalid := range []struct {
		target  string
		body    string
		ifMatch string
	}{
		{target: "/v1/queue/control", body: `{"paused":true}`},
		{target: "/v1/queue/control", body: `{}`, ifMatch: `"2"`},
		{target: "/v1/queue/control", body: `{"paused":true,"extra":1}`, ifMatch: `"2"`},
		{target: "/v1/queue/control", body: `{"paused":true}`, ifMatch: `W/"2"`},
		{target: "/v1/queue/control?ownerId=user-2", body: `{"paused":true}`, ifMatch: `"2"`},
	} {
		request := authenticatedRequest(
			http.MethodPut, invalid.target, bytes.NewReader([]byte(invalid.body)),
		)
		request.Header.Set("Content-Type", "application/json")
		if invalid.ifMatch != "" {
			request.Header.Set("If-Match", invalid.ifMatch)
		}
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, request)
		if response.Code != http.StatusBadRequest {
			t.Errorf("invalid Queue control request %s = %d: %s", request.URL, response.Code, response.Body.String())
		}
	}
}

func TestRunDetailJoinsImmutableObjectiveTypedPlanInputsAndCursor(t *testing.T) {
	fixture := newHandlerFixture(t)
	snapshot, _, err := configload.LoadUnionReadOnly("../../config/testdata/valid", filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := snapshot.Workflow("artifact-copy@1")
	if err != nil {
		t.Fatal(err)
	}
	stage := workflow.Stages[workflow.EntryStage]
	stageSnapshot, err := json.Marshal(stage)
	if err != nil {
		t.Fatal(err)
	}
	created := time.Date(2026, 8, 30, 12, 0, 0, 0, time.UTC)
	projectID := "project-detail"
	fixture.runs.runs["run-detail"] = runstore.WorkflowRun{
		RunID: "run-detail", OwnerID: "user-1", WorkflowName: "artifact-copy", WorkflowVersion: "1",
		ProjectID:  &projectID,
		Parameters: map[string]string{"objective": "copy safely"}, State: runstore.RunRunning,
		CreatedAt: created, UpdatedAt: created.Add(time.Minute), StartedAt: timeTestPointer(created.Add(time.Second)),
	}
	user, _ := fixture.artifacts.User("user-1")
	source, err := user.Write(
		t.Context(), contracts.ArtifactRef{Namespace: "projects", Name: "source"},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("source")}, nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := artifactstest.ForkInput(t.Context(), fixture.artifacts, "user-1", source.Ref, "run-detail", "source"); err != nil {
		t.Fatal(err)
	}
	sessionID, invocationID := "session-detail", "invocation-detail"
	fixture.runs.executions["run-detail"] = []runstore.StageExecution{{
		StageExecutionID: "stage-detail", RunID: "run-detail", StageName: "copy", Attempt: 1,
		ExecutionConfigVariant: runstore.StageExecutionConfigBase,
		StageSpecSnapshot:      stageSnapshot, State: runstore.StageRunning,
		PlannerSessionID: &sessionID, PlannerInvocationID: &invocationID,
		CreatedAt: created.Add(2 * time.Minute), UpdatedAt: created.Add(3 * time.Minute),
		PlannerStartedAt: timeTestPointer(created.Add(2*time.Minute + time.Second)),
	}}
	fixture.plans.plans["stage-detail"] = planner.PlannerPlanProjection{
		Revision: 1,
		Subtasks: []planner.PlannerSubtask{{
			ID: "0", Objective: "Inspect the exact input", Instructions: "Use the declared tools",
			Status: planner.PlannerSubtaskPending,
		}},
		CurrentSubtaskID: "0",
	}
	fixture.runs.eventCursors["run-detail"] = runstore.WorkflowRunEventCursor{
		Generation: "events-detail", Sequence: 17,
	}
	sourceRevision, targetRevision := "run-output-1", "project-output-1"
	fixture.runs.outputPublications["run-detail"] = []runstore.RunOutputPublication{{
		RunID: "run-detail", ProjectID: projectID, OutputName: "result",
		Status:    runstore.OutputPublicationPublished,
		Source:    contracts.ArtifactRef{Namespace: "outputs", Name: "result", Revision: &sourceRevision},
		Target:    &contracts.ArtifactRef{Namespace: "outputs", Name: "result", Revision: &targetRevision},
		CreatedAt: created.Add(4 * time.Minute),
	}}

	response := serveQuery(t, fixture.handler, "/v1/runs/run-detail")
	if response.Code != http.StatusOK {
		t.Fatalf("Run detail = %d: %s", response.Code, response.Body.String())
	}
	var result runStatusResponse
	decodeQueryResponse(t, response, &result)
	if result.Deletable || result.Parameters["objective"] != "copy safely" || result.Inputs["source"].Revision == nil ||
		result.EventCursor == nil || result.EventCursor.Sequence != "17" ||
		result.ActiveStageExecutionID == nil || *result.ActiveStageExecutionID != "stage-detail" ||
		len(result.Attempts) != 1 || result.Attempts[0].Objective != stage.Objective ||
		result.Attempts[0].Plan == nil || result.Attempts[0].Plan.Revision != 1 ||
		result.Attempts[0].ExecutionConfig.Agents["builder"].Origins.ModelPolicy == "" ||
		result.Attempts[0].ExecutionConfig.Agents["builder"].Model != stage.ExecutionConfig.Agents["builder"].ModelPolicy.Model ||
		len(result.OutputPublications) != 1 ||
		result.OutputPublications[0].Status != runstore.OutputPublicationPublished ||
		result.OutputPublications[0].Target == nil {
		t.Fatalf("joined Run detail = %+v", result)
	}
	if strings.Contains(response.Body.String(), stage.Instructions.Text) ||
		strings.Contains(response.Body.String(), "llmGatewayUrl") {
		t.Fatalf("Run detail leaked private resolved values: %s", response.Body.String())
	}
}

func TestArtifactQueriesPreserveExactHistoryLineageAndRunOwnership(t *testing.T) {
	fixture := newHandlerFixture(t)
	user, _ := fixture.artifacts.User("user-1")
	first, err := user.Write(
		t.Context(), contracts.ArtifactRef{Namespace: "projects", Name: "source"},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("first")}, nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	second, err := user.Write(
		t.Context(), contracts.ArtifactRef{Namespace: "projects", Name: "source"},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("second")}, first.Ref.Revision,
	)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := user.Write(
		t.Context(), contracts.ArtifactRef{Namespace: "projects", Name: "other"},
		artifacts.Payload{MediaType: "application/json", Data: []byte(`{}`)}, nil,
	); err != nil {
		t.Fatal(err)
	}
	fixture.runs.runs["run-artifacts"] = queryRun(
		"run-artifacts", "user-1", runstore.RunRunning,
		time.Date(2026, 8, 30, 12, 0, 0, 0, time.UTC),
	)
	if _, err := artifactstest.ForkInput(t.Context(), fixture.artifacts, "user-1", first.Ref, "run-artifacts", "source"); err != nil {
		t.Fatal(err)
	}

	list := serveQuery(t, fixture.handler, "/v1/artifacts?namespace=projects&limit=1")
	var page artifactPageResponse
	decodeQueryResponse(t, list, &page)
	if list.Code != http.StatusOK || len(page.Items) != 1 || !page.Page.HasMore || page.Page.NextCursor == nil {
		t.Fatalf("Artifact page = status %d, %+v", list.Code, page)
	}
	next := serveQuery(
		t, fixture.handler,
		"/v1/artifacts?namespace=projects&limit=1&cursor="+url.QueryEscape(*page.Page.NextCursor),
	)
	var nextPage artifactPageResponse
	decodeQueryResponse(t, next, &nextPage)
	if next.Code != http.StatusOK || len(nextPage.Items) != 1 || nextPage.Items[0].Ref.Name == page.Items[0].Ref.Name {
		t.Fatalf("second Artifact page = status %d, %+v", next.Code, nextPage)
	}

	metadata := serveQuery(
		t, fixture.handler, "/v1/artifacts/projects/source/metadata?revision="+url.QueryEscape(*first.Ref.Revision),
	)
	var exact artifacts.Metadata
	decodeQueryResponse(t, metadata, &exact)
	if metadata.Code != http.StatusOK || exact.Current || exact.Ref.Revision == nil ||
		*exact.Ref.Revision != *first.Ref.Revision || exact.Size != 5 {
		t.Fatalf("exact Artifact metadata = status %d, %+v", metadata.Code, exact)
	}
	versions := serveQuery(t, fixture.handler, "/v1/artifacts/projects/source/versions?limit=1")
	var history artifactPageResponse
	decodeQueryResponse(t, versions, &history)
	if versions.Code != http.StatusOK || len(history.Items) != 1 || !history.Items[0].Current ||
		history.Items[0].Ref.Revision == nil || *history.Items[0].Ref.Revision != *second.Ref.Revision ||
		!history.Page.HasMore {
		t.Fatalf("Artifact history = status %d, %+v", versions.Code, history)
	}
	lineage := serveQuery(
		t, fixture.handler, "/v1/artifacts/projects/source/lineage?revision="+url.QueryEscape(*first.Ref.Revision),
	)
	var provenance artifactLineagePageResponse
	decodeQueryResponse(t, lineage, &provenance)
	if lineage.Code != http.StatusOK || len(provenance.Items) != 1 ||
		provenance.Items[0].Kind != artifacts.LineageInputFork ||
		provenance.Items[0].SourceScope != artifacts.ScopeUser ||
		provenance.Items[0].TargetScope != artifacts.ScopeRun ||
		strings.Contains(lineage.Body.String(), "user-1") || strings.Contains(lineage.Body.String(), "run-artifacts") {
		t.Fatalf("Artifact lineage = status %d, body %s", lineage.Code, lineage.Body.String())
	}

	runList := serveQuery(t, fixture.handler, "/v1/runs/run-artifacts/artifacts")
	var runPage artifactPageResponse
	decodeQueryResponse(t, runList, &runPage)
	if runList.Code != http.StatusOK || len(runPage.Items) != 1 || runPage.Items[0].Ref.Namespace != "inputs" {
		t.Fatalf("RunScope Artifact page = status %d, %+v", runList.Code, runPage)
	}
	download := serveQuery(t, fixture.handler, "/v1/runs/run-artifacts/artifacts/inputs/source")
	if download.Code != http.StatusOK || download.Body.String() != "first" || download.Header().Get("ETag") == "" {
		t.Fatalf("RunScope download = %d, headers %v, body %q", download.Code, download.Header(), download.Body.String())
	}
	for _, runID := range []string{"lineage-a", "lineage-b"} {
		if _, err := artifactstest.ForkInput(t.Context(), fixture.artifacts, "user-1", second.Ref, runID, "source"); err != nil {
			t.Fatal(err)
		}
	}
	currentLineage := serveQuery(t, fixture.handler, "/v1/artifacts/projects/source/lineage?limit=1")
	var firstLineagePage artifactLineagePageResponse
	decodeQueryResponse(t, currentLineage, &firstLineagePage)
	if currentLineage.Code != http.StatusOK || len(firstLineagePage.Items) != 1 ||
		!firstLineagePage.Page.HasMore || firstLineagePage.Page.NextCursor == nil {
		t.Fatalf("current lineage page = %d, %+v", currentLineage.Code, firstLineagePage)
	}
	if _, err := user.Write(
		t.Context(), contracts.ArtifactRef{Namespace: "projects", Name: "source"},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("third")}, second.Ref.Revision,
	); err != nil {
		t.Fatal(err)
	}
	continuedLineage := serveQuery(
		t, fixture.handler,
		"/v1/artifacts/projects/source/lineage?limit=1&cursor="+
			url.QueryEscape(*firstLineagePage.Page.NextCursor),
	)
	var secondLineagePage artifactLineagePageResponse
	decodeQueryResponse(t, continuedLineage, &secondLineagePage)
	if continuedLineage.Code != http.StatusOK || len(secondLineagePage.Items) != 1 ||
		secondLineagePage.Items[0].Source.Revision == nil ||
		*secondLineagePage.Items[0].Source.Revision != *second.Ref.Revision {
		t.Fatalf("lineage cursor did not pin selected revision = %d, %+v", continuedLineage.Code, secondLineagePage)
	}

	malformed := serveQuery(t, fixture.handler, "/v1/artifacts/projects/source/metadata?revision=bad+revision")
	if malformed.Code != http.StatusBadRequest {
		t.Fatalf("malformed revision = %d: %s", malformed.Code, malformed.Body.String())
	}
	stored := fixture.runs.runs["run-artifacts"]
	stored.OwnerID = "user-2"
	fixture.runs.runs["run-artifacts"] = stored
	queriesBefore := fixture.repository.queryReads
	foreign := serveQuery(t, fixture.handler, "/v1/runs/run-artifacts/artifacts/inputs/source/metadata")
	if foreign.Code != http.StatusNotFound || fixture.repository.queryReads != queriesBefore {
		t.Fatalf("foreign RunScope query = %d, reads before/after %d/%d", foreign.Code, queriesBefore, fixture.repository.queryReads)
	}
}

func TestUserArtifactNamespaceExclusionPrecedesPagination(t *testing.T) {
	fixture := newHandlerFixture(t)
	user, _ := fixture.artifacts.User("user-1")
	for _, ref := range []contracts.ArtifactRef{
		{Namespace: "docs", Name: "first"},
		{Namespace: "skills", Name: "hidden"},
		{Namespace: "zeta", Name: "last"},
	} {
		if _, err := user.Write(
			t.Context(), ref,
			artifacts.Payload{MediaType: "text/plain", Data: []byte(ref.Name)}, nil,
		); err != nil {
			t.Fatal(err)
		}
	}

	first := serveQuery(t, fixture.handler, "/v1/artifacts?excludeNamespace=skills&limit=1")
	var firstPage artifactPageResponse
	decodeQueryResponse(t, first, &firstPage)
	if first.Code != http.StatusOK || len(firstPage.Items) != 1 ||
		firstPage.Items[0].Ref.Namespace != "docs" || !firstPage.Page.HasMore ||
		firstPage.Page.NextCursor == nil {
		t.Fatalf("first excluded page = %d, %+v", first.Code, firstPage)
	}
	second := serveQuery(
		t, fixture.handler,
		"/v1/artifacts?excludeNamespace=skills&limit=1&cursor="+
			url.QueryEscape(*firstPage.Page.NextCursor),
	)
	var secondPage artifactPageResponse
	decodeQueryResponse(t, second, &secondPage)
	if second.Code != http.StatusOK || len(secondPage.Items) != 1 ||
		secondPage.Items[0].Ref.Namespace != "zeta" || secondPage.Page.HasMore {
		t.Fatalf("second excluded page = %d, %+v", second.Code, secondPage)
	}

	exactSkills := serveQuery(t, fixture.handler, "/v1/artifacts?namespace=skills")
	var skillPage artifactPageResponse
	decodeQueryResponse(t, exactSkills, &skillPage)
	if exactSkills.Code != http.StatusOK || len(skillPage.Items) != 1 ||
		skillPage.Items[0].Ref.Name != "hidden" {
		t.Fatalf("exact Skill page = %d, %+v", exactSkills.Code, skillPage)
	}

	wrongFilterCursor := serveQuery(
		t, fixture.handler,
		"/v1/artifacts?limit=1&cursor="+url.QueryEscape(*firstPage.Page.NextCursor),
	)
	if wrongFilterCursor.Code != http.StatusBadRequest {
		t.Fatalf("cursor without exclusion = %d: %s", wrongFilterCursor.Code, wrongFilterCursor.Body.String())
	}
}

func TestPublicArtifactLineageHidesAuditImportStagingEdge(t *testing.T) {
	fixture := newHandlerFixture(t)
	user, err := fixture.artifacts.User("user-1")
	if err != nil {
		t.Fatal(err)
	}
	source, err := user.Write(
		t.Context(), contracts.ArtifactRef{Namespace: "results", Name: "source"},
		artifacts.Payload{MediaType: "application/json", Data: []byte(`{}`)}, nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	targetRevision := "hidden-revision"
	userScope, err := artifacts.UserScope("user-1")
	if err != nil {
		t.Fatal(err)
	}
	projectScope, err := artifacts.ProjectScope("project-staging")
	if err != nil {
		t.Fatal(err)
	}
	fixture.repository.lineage = append(fixture.repository.lineage, fakeLineageEdge{
		edge: artifacts.LineageEdge{
			Kind:        artifacts.LineageAuditImport,
			SourceScope: artifacts.ScopeUser, Source: source.Ref,
			TargetScope: artifacts.ScopeProject,
			Target: contracts.ArtifactRef{
				Namespace: "audit-staging", Name: "result", Revision: &targetRevision,
			},
			CreatedAt: time.Now().UTC(),
		},
		source: userScope, target: projectScope,
	})
	response := serveQuery(t, fixture.handler, "/v1/artifacts/results/source/lineage")
	var page artifactLineagePageResponse
	decodeQueryResponse(t, response, &page)
	if response.Code != http.StatusOK || len(page.Items) != 0 ||
		strings.Contains(response.Body.String(), "audit-staging") {
		t.Fatalf("public lineage exposed Audit staging = %d %s", response.Code, response.Body.String())
	}
}

func serveQuery(t *testing.T, handler http.Handler, target string) *httptest.ResponseRecorder {
	t.Helper()
	request := authenticatedRequest(http.MethodGet, target, bytes.NewReader(nil))
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, request)
	return response
}

func decodeQueryResponse(t *testing.T, response *httptest.ResponseRecorder, target any) {
	t.Helper()
	if err := json.Unmarshal(response.Body.Bytes(), target); err != nil {
		t.Fatalf("decode query response %d %q: %v", response.Code, response.Body.String(), err)
	}
}

func queryRun(
	runID, ownerID string, state runstore.WorkflowRunState, createdAt time.Time,
) runstore.WorkflowRun {
	return runstore.WorkflowRun{
		RunID: runID, OwnerID: ownerID, WorkflowName: "artifact-copy", WorkflowVersion: "1",
		Parameters: map[string]string{}, State: state, CreatedAt: createdAt, UpdatedAt: createdAt,
	}
}

func tamperCursor(value string) string {
	if strings.HasSuffix(value, "A") {
		return value[:len(value)-1] + "B"
	}
	return value[:len(value)-1] + "A"
}

func timeTestPointer(value time.Time) *time.Time { return &value }

func TestRunFailuresCursorAndScope(t *testing.T) {
	fixture := newHandlerFixture(t)
	const path = "/v1/run-failures?"
	var reads []runstore.FailureQuery
	fixture.runs.failureRead = func(q runstore.FailureQuery) (runstore.FailureOverview, error) {
		reads = append(reads, q)
		return runstore.FailureOverview{Items: []runstore.FailedRun{{RunID: "run-b", FinishedAt: q.AsOf.Add(-time.Hour)}, {RunID: "run-a", FinishedAt: q.AsOf.Add(-time.Hour)}}}, nil
	}
	for _, invalid := range []string{"days=8", "days=7&days=30", "projectId=", "scope=both", "cause=/", "cursor=x", "limit=0"} {
		if r := serveQuery(t, fixture.handler, path+invalid); r.Code != http.StatusBadRequest {
			t.Fatalf("%s: %d", invalid, r.Code)
		}
	}
	const filters = "limit=1&days=30&scope=eval&projectId=shop&cause=~other"
	first := serveQuery(t, fixture.handler, path+filters)
	var page struct {
		Items []runstore.FailedRun `json:"items"`
		Page  pageInfoResponse     `json:"page"`
	}
	decodeQueryResponse(t, first, &page)
	if first.Code != 200 || len(reads) != 1 || len(page.Items) != 1 || page.Page.NextCursor == nil {
		t.Fatalf("first: %d, %+v", first.Code, page)
	}
	q := reads[0]
	if q.OwnerID != "user-1" || q.Scope != "eval" || q.Days != 30 || q.ProjectID != "shop" || q.Cause != "~other" || q.Limit != 2 {
		t.Fatalf("scope: %+v", q)
	}
	cursor := "&cursor=" + url.QueryEscape(*page.Page.NextCursor)
	for _, changed := range []string{"scope=eval", "projectId=shop", "days=30", "cause=~other"} {
		other := strings.Replace(filters, "&"+changed, "", 1)
		if r := serveQuery(t, fixture.handler, path+other+cursor); r.Code != http.StatusBadRequest {
			t.Fatalf("cursor accepted for %s", other)
		}
	}
	second := serveQuery(t, fixture.handler, path+filters+cursor)
	if second.Code != 200 || len(reads) != 2 || !reads[1].AsOf.Equal(q.AsOf) || reads[1].BeforeID != "run-b" || reads[1].Before == nil || !reads[1].Before.Equal(page.Items[0].FinishedAt) {
		t.Fatalf("second: %d, %+v", second.Code, reads)
	}
	if r := serveQuery(t, fixture.handler, path+"scope=all"); r.Code != 200 || reads[len(reads)-1].Scope != "all" {
		t.Fatal("combined scope unavailable")
	}
}

func TestSharedRunSpendModelFilterMatchesObservedNames(t *testing.T) {
	var fixture struct {
		Cases []struct {
			Models map[string]string
			Valid  bool
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "llm-model-usage.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	f := newHandlerFixture(t)
	reads := 0
	f.runs.spendRead = func(q runstore.SpendQuery) (runstore.SpendOverview, error) {
		reads++
		return runstore.SpendOverview{}, nil
	}
	check := func(key string, valid bool) {
		t.Helper()
		before := reads
		r := serveQuery(t, f.handler, "/v1/run-spend?group=run&facet=model&value="+url.QueryEscape(key))
		if valid {
			if r.Code != http.StatusOK || reads != before+1 {
				t.Errorf("valid %d-byte key: HTTP %d, reads %d", len(key), r.Code, reads-before)
			}
		} else if r.Code != http.StatusBadRequest || reads != before {
			t.Errorf("invalid %d-byte key: HTTP %d, reads %d", len(key), r.Code, reads-before)
		} else {
			assertErrorCode(t, r, "invalid_request")
		}
	}
	for _, c := range fixture.Cases {
		if model, ok := c.Models["main"]; ok {
			check("model:"+model, c.Valid)
		}
	}
	check("other", true)
	check("unattributed", true)
	check("model:", false)
}

func TestRunSpendScopeAndKeyset(t *testing.T) {
	now := time.Date(2026, 12, 14, 7, 21, 33, 123456789, time.UTC)
	cutoff := now.Truncate(time.Microsecond)
	fixture := newHandlerFixtureWithAuth(t, "../../config/testdata/valid", newTestAuthentication(t), mustTestOrigins(t), false, nil, func(s *testServices) {
		s.Now = func() time.Time { return now }
	})
	const path = "/v1/run-spend?"
	var reads []runstore.SpendQuery
	fixture.runs.spendRead = func(q runstore.SpendQuery) (runstore.SpendOverview, error) {
		reads = append(reads, q)
		return runstore.SpendOverview{Items: []runstore.SpendRow{{Key: "run-b", Score: "0.15", Tie: "first"}, {Key: "run-a"}}}, nil
	}
	for _, invalid := range []string{"days=14", "scope=both", "order=latest", "group=model&order=change", "group=run&order=count", "value=x", "facet=coverage&value=partial", "group=run&facet=day&value=2026-02-31", "group=run&facet=model&value=model:%00", "group=run&facet=workflow", "order=", "group=run&group=project", "projectId=", "cursor=x"} {
		if r := serveQuery(t, fixture.handler, path+invalid); r.Code != 400 {
			t.Fatalf("%s: %d", invalid, r.Code)
		}
	}
	const filters = "limit=1&days=30&scope=eval&projectId=shop&group=run&order=latest&facet=model&value=model:abc"
	first := serveQuery(t, fixture.handler, path+filters)
	var page struct {
		AsOf  time.Time           `json:"asOf"`
		Items []runstore.SpendRow `json:"items"`
		Page  pageInfoResponse    `json:"page"`
	}
	decodeQueryResponse(t, first, &page)
	if first.Code != 200 || len(reads) != 1 || len(page.Items) != 1 || page.Page.NextCursor == nil {
		t.Fatalf("first: %d %+v", first.Code, page)
	}
	q := reads[0]
	if q.OwnerID != "user-1" || q.Scope != "eval" || q.Days != 30 || !q.End.Equal(cutoff) || !page.AsOf.Equal(cutoff) || q.ProjectID != "shop" || q.Value != "model:abc" || q.Limit != 2 {
		t.Fatalf("scope: %+v", q)
	}
	now = now.Add(24 * time.Hour)
	cursor := "&cursor=" + url.QueryEscape(*page.Page.NextCursor)
	if r := serveQuery(t, fixture.handler, path+strings.Replace(filters, "scope=eval", "scope=all", 1)+cursor); r.Code != 400 {
		t.Fatal("evaluation cursor accepted for all Runs")
	}
	for _, changed := range []string{"scope=eval", "days=30", "projectId=shop", "order=latest", "&facet=model&value=model:abc"} {
		if r := serveQuery(t, fixture.handler, path+strings.Replace(filters, changed, "", 1)+cursor); r.Code != 400 {
			t.Errorf("cursor accepted for %s", changed)
		}
	}
	if r := serveQuery(t, fixture.handler, path+filters+cursor); r.Code != 200 || len(reads) != 2 || reads[1].BeforeScore != "0.15" || reads[1].BeforeTie != "first" || !reads[1].End.Equal(q.End) {
		t.Fatalf("second: %d %+v", r.Code, reads)
	}
	unknown := path + strings.Replace(filters, "model:abc", "unattributed", 1)
	if r := serveQuery(t, fixture.handler, unknown); r.Code != 200 || reads[len(reads)-1].Value != "unattributed" || !reads[len(reads)-1].End.Equal(cutoff.AddDate(0, 0, 1)) {
		t.Fatalf("unattributed tokens: %d %+v", r.Code, reads)
	}
	if r := serveQuery(t, fixture.handler, unknown+cursor); r.Code != 400 {
		t.Fatal("cursor for named model reused for unattributed usage")
	}
}

func TestRunPerformanceCutoff(t *testing.T) {
	fixture := newHandlerFixture(t)
	response := serveQuery(t, fixture.handler, "/v1/run-performance?days=7")
	var page struct {
		runstore.PerformanceOverview
		AsOf time.Time `json:"asOf"`
	}
	decodeQueryResponse(t, response, &page)
	if response.Code != http.StatusOK || !page.AsOf.Equal(time.Date(2026, 8, 29, 12, 0, 0, 0, time.UTC)) || len(page.Daily) != 7 || page.Daily[0].Day != "2026-08-23" || page.Daily[6].Day != "2026-08-29" {
		t.Fatalf("performance: %d %+v", response.Code, page)
	}
}

func TestRunSpendAndPerformanceRequireTimestampCursors(t *testing.T) {
	fixture := newHandlerFixture(t)
	cursors := pageCursors{key: sha256.Sum256([]byte(testBearerToken))}
	const cutoff = "2026-08-29T04:15:33.123456Z"
	for _, tc := range []struct{ path, kind string }{
		{"/v1/run-spend", `run-spend:"user-1":project:7:"":"project":"spend":"":""`},
		{"/v1/run-performance", `run-performance:"user-1":project:7:"":"workflow":"elapsed":"":""`},
	} {
		t.Run(strings.TrimPrefix(tc.path, "/v1/"), func(t *testing.T) {
			request := func(end string) *httptest.ResponseRecorder {
				t.Helper()
				cursor, err := cursors.encodePageCursor(tc.kind, end, "1", "tie")
				if err != nil {
					t.Fatal(err)
				}
				return serveQuery(t, fixture.handler, tc.path+"?cursor="+url.QueryEscape(cursor))
			}
			// A valid signed continuation proves the kind and key match this handler.
			ok := request(cutoff)
			var page struct {
				AsOf string `json:"asOf"`
			}
			decodeQueryResponse(t, ok, &page)
			if ok.Code != http.StatusOK || page.AsOf != cutoff {
				t.Fatalf("timestamp continuation: %d %q", ok.Code, page.AsOf)
			}
			if got := request("2026-08-29"); got.Code != http.StatusBadRequest || !strings.Contains(got.Body.String(), "invalid_request") {
				t.Fatalf("date-only cutoff: %d %s", got.Code, got.Body)
			}
		})
	}
	if got := serveQuery(t, fixture.handler, "/v1/run-spend?group=run&facet=day&value=2026-08-29"); got.Code != http.StatusOK {
		t.Fatalf("day filter: %d", got.Code)
	}
}
