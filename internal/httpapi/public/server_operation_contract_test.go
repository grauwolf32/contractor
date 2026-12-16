package public

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/getkin/kin-openapi/openapi3"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/artifactstest"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auth"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
	"github.com/grauwolf32/contractor/internal/runservice"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
)

func publicOperationWorkflow(t *testing.T) resolved.ResolvedWorkflow {
	t.Helper()
	root := configtest.CopyWithPolicies(t, publicCatalogFixture)
	data, err := os.ReadFile("../../config/testdata/server-operations/workflows/join.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "workflows", "sitemap_join.yaml"), data, 0600); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := catalog.Workflow("sitemap-join@1")
	if err != nil {
		t.Fatal(err)
	}
	return workflow
}

func TestPublicServerOperationProjectionContracts(t *testing.T) {
	t.Run("repeat", publicRepeatProjection)
	workflow := publicOperationWorkflow(t)
	body, err := json.Marshal(workflowResourceReadModel(workflow))
	if err != nil {
		t.Fatal(err)
	}
	var value map[string]any
	if err := json.Unmarshal(body, &value); err != nil {
		t.Fatal(err)
	}
	document := loadPublicOpenAPI(t)
	if err := document.Components.Schemas["WorkflowResource"].Value.VisitJSON(value, openapi3.EnableJSONSchema2020()); err != nil {
		t.Fatalf("operation projection: %s: %v", body, err)
	}
	var typed publicapi.WorkflowResource
	if err := json.Unmarshal(body, &typed); err != nil {
		t.Fatal(err)
	}
	stage := typed.Stages["join-api"]
	if stage.Operation == nil || stage.Planner != nil || stage.Instructions != nil || len(stage.Agents) != 0 {
		t.Fatalf("generated client invents a Planner: %+v", stage)
	}
	stageValue := value["stages"].(map[string]any)["join-api"].(map[string]any)
	for _, member := range []string{"planner", "instructions"} {
		stageValue[member] = nil
		if err := document.Components.Schemas["WorkflowStageContract"].Value.VisitJSON(stageValue, openapi3.EnableJSONSchema2020()); err == nil {
			t.Fatalf("public schema accepts operation and %s", member)
		}
		delete(stageValue, member)
	}
}

func TestPublicServerOperationFailOnSuccessContracts(t *testing.T) {
	workflow := publicOperationWorkflow(t)
	stage := workflow.Stages[workflow.EntryStage]
	stage.On.Succeeded = resolved.TransitionAction{Kind: resolved.TransitionFail}
	workflow.Stages[workflow.EntryStage] = stage
	if err := resolved.ValidateWorkflowGraph(workflow); err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(workflowResourceReadModel(workflow))
	if err != nil {
		t.Fatal(err)
	}
	var value map[string]any
	if err := json.Unmarshal(body, &value); err != nil {
		t.Fatal(err)
	}
	document := loadPublicOpenAPI(t)
	if err := document.Components.Schemas["WorkflowResource"].Value.VisitJSON(value, openapi3.EnableJSONSchema2020()); err != nil {
		t.Fatalf("valid fail-on-success projection rejected: %v", err)
	}
	var typed publicapi.WorkflowResource
	if err := json.Unmarshal(body, &typed); err != nil {
		t.Fatal(err)
	}
	succeeded, err := typed.Stages[workflow.EntryStage].On.Succeeded.AsWorkflowFailTransition()
	if err != nil || succeeded.Kind != publicapi.WorkflowFailTransitionKindFail {
		t.Fatalf("generated fail transition: %+v, %v", succeeded, err)
	}
	for _, invalid := range []map[string]any{
		{"kind": "retry", "maxAttempts": 2, "then": map[string]any{"kind": "fail"}},
		{"kind": "escalate", "maxAttempts": 2, "executionConfig": map[string]any{"effective": map[string]any{"agents": map[string]any{}}}, "then": map[string]any{"kind": "fail"}},
		{"kind": "unknown"},
	} {
		if err := document.Components.Schemas["WorkflowSucceededTransition"].Value.VisitJSON(invalid, openapi3.EnableJSONSchema2020()); err == nil {
			t.Fatalf("unsupported successful transition accepted: %v", invalid)
		}
	}
}

func storedOperationRun(t *testing.T, workflow resolved.ResolvedWorkflow) (*runstore.PostgresStore, *artifacts.Service, func(string) *httptest.ResponseRecorder) {
	t.Helper()
	ctx := t.Context()
	pool := isolatedPublicPool(t, ctx)
	stage := workflow.Stages[workflow.EntryStage]
	snapshot, err := json.Marshal(workflow)
	if err != nil {
		t.Fatal(err)
	}
	stageJSON, err := json.Marshal(stage)
	if err != nil {
		t.Fatal(err)
	}
	storage := artifactpgtest.NewStorage()
	runs := runstore.NewPostgresStore(pool, storage)
	if _, err := runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{
		RunID: "run-operation", OwnerID: "user-1", WorkflowName: workflow.Ref.Name, WorkflowVersion: workflow.Ref.Version,
		WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: snapshot, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot(), LaneClass: resolved.LaneClassTool,
	}); err != nil {
		t.Fatal(err)
	}
	for _, transition := range [][2]runstore.WorkflowRunState{{runstore.RunInitializing, runstore.RunPending}, {runstore.RunPending, runstore.RunRunning}} {
		if _, err := runs.TransitionRun(ctx, "run-operation", transition[0], transition[1], runstore.Reason{Code: "admitted"}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := runs.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{
		RunID: "run-operation", StageExecutionID: "stage-operation", StageName: workflow.EntryStage, Attempt: 1, LaneClass: resolved.LaneClassTool,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageJSON, StageContextSchemaVersion: contracts.APIVersion,
	}); err != nil {
		t.Fatal(err)
	}
	details, err := runservice.NewRunDetailReader(runservice.PostgresRunDetailTransaction(pool, storage, nil, nil))
	if err != nil {
		t.Fatal(err)
	}
	handlers := &runHandlers{RunDependencies: RunDependencies{RunDetails: details}}
	return runs, artifacts.NewService(storage.Repository(pool)), func(owner string) *httptest.ResponseRecorder {
		request := httptest.NewRequest(http.MethodGet, "/v1/runs/run-operation", nil)
		request.SetPathValue("runId", "run-operation")
		request = request.WithContext(auth.WithPrincipal(ctx, auth.Principal{UserID: owner}))
		response := httptest.NewRecorder()
		serve(handlers.getRun)(response, request)
		return response
	}
}

func TestPostgresTerminalOperationHistory(t *testing.T) {
	ctx := t.Context()
	workflow := publicOperationWorkflow(t)
	stage := workflow.Stages[workflow.EntryStage]
	stage.Operation.Ref = "archived-tool@1"
	runs, service, get := storedOperationRun(t, workflow)
	if response := get("user-1"); response.Code == http.StatusOK {
		t.Fatal("unregistered active operation accepted")
	}
	if err := runs.EnterAborting(ctx, runstore.EnterAbortingParams{
		StageExecutionID: "stage-operation", ExpectedState: runstore.StagePreparing, TerminationSchemaVersion: contracts.APIVersion,
		Termination: runstore.StageTermination{Outcome: runstore.TerminationInterrupted, Phase: runstore.TerminationPreparing, Code: "test_failure", Message: "Recorded failure", OccurredAt: time.Now()},
		AbortID:     "stop", Deadline: time.Now().Add(time.Minute), Reason: runstore.Reason{Code: "test_failure"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := runs.CompleteStageTermination(ctx, "stage-operation"); err != nil {
		t.Fatal(err)
	}
	if err := artifactstest.FreezeOutputs(ctx, service, "run-operation"); err != nil {
		t.Fatal(err)
	}
	if _, err := runs.RecordStageTransitionDecision(ctx, runstore.RecordStageTransitionDecisionParams{SourceExecutionID: "stage-operation", RunID: "run-operation", Action: runstore.StageTransitionFail}); err != nil {
		t.Fatal(err)
	}
	if _, err := runs.TransitionRun(ctx, "run-operation", runstore.RunRunning, runstore.RunFailed, runstore.Reason{Code: "test_failure"}); err != nil {
		t.Fatal(err)
	}
	if response := get("other"); response.Code != http.StatusNotFound {
		t.Fatalf("foreign history: %d", response.Code)
	}
	response := get("user-1")
	if response.Code != http.StatusOK {
		t.Fatalf("terminal history: %d %s", response.Code, response.Body)
	}
	var body map[string]any
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if err := loadPublicOpenAPI(t).Components.Schemas["RunStatus"].Value.VisitJSON(body, openapi3.EnableJSONSchema2020()); err != nil {
		t.Fatal(err)
	}
	var status publicapi.RunStatus
	if err := json.Unmarshal(response.Body.Bytes(), &status); err != nil {
		t.Fatal(err)
	}
	if len(status.Attempts) != 1 || status.ResumeStageExecutionId != nil {
		t.Fatal("expected historical attempt and no continuation")
	}
	attempt := status.Attempts[0]
	if attempt.UnavailableOperation == nil || *attempt.UnavailableOperation != stage.Operation.Ref || attempt.Objective == nil || *attempt.Objective != stage.Objective ||
		attempt.State != "interrupted" || attempt.Termination == nil || attempt.Termination.Message != "Recorded failure" {
		t.Fatal("missing recorded facts or wrong operation selector")
	}
	if _, err := runs.ResumeFailedRun(ctx, "user-1", "run-operation", "stage-operation", "next"); !errors.Is(err, runstore.ErrConflict) {
		t.Fatalf("resume: %v", err)
	}
	if _, err := runs.GetStageExecution(ctx, "next"); !errors.Is(err, runstore.ErrNotFound) {
		t.Fatalf("unexpected resume attempt: %v", err)
	}
}

func TestPostgresPublicOperationStageAttemptContract(t *testing.T) {
	_, _, get := storedOperationRun(t, publicOperationWorkflow(t))
	response := get("user-1")
	if response.Code != http.StatusOK {
		t.Fatalf("read persisted operation attempt: %d %s", response.Code, response.Body.String())
	}
	var body map[string]any
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	attempt := body["attempts"].([]any)[0].(map[string]any)
	config := attempt["executionConfig"].(map[string]any)
	agents, ok := config["agents"].(map[string]any)
	if !ok || len(agents) != 0 {
		t.Fatalf("operation agents must be an empty object: %v", config["agents"])
	}
	document := loadPublicOpenAPI(t)
	if err := document.Components.Schemas["RunStatus"].Value.VisitJSON(body, openapi3.EnableJSONSchema2020()); err != nil {
		t.Fatalf("persisted operation Run rejected by public contract: %v", err)
	}
	for _, variant := range []string{"missing", "null"} {
		delete(config, "agents")
		if variant == "null" {
			config["agents"] = nil
		}
		if err := document.Components.Schemas["StageExecutionConfig"].Value.VisitJSON(config, openapi3.EnableJSONSchema2020()); err == nil {
			t.Fatalf("%s agents accepted", variant)
		}
	}
}

func publicRepeatProjection(t *testing.T) {
	root := configtest.CopyWithPolicies(t, publicCatalogFixture)
	data, err := os.ReadFile("../../config/testdata/workflow-repeat/workflow.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(root, "workflows/repeat.yaml"), data, 0600); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := catalog.Workflow("bounded-repeat@1")
	if err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(workflowResourceReadModel(workflow))
	if err != nil {
		t.Fatal(err)
	}
	var value map[string]any
	if err = json.Unmarshal(body, &value); err != nil {
		t.Fatal(err)
	}
	document := loadPublicOpenAPI(t)
	if err = document.Components.Schemas["WorkflowResource"].Value.VisitJSON(value, openapi3.EnableJSONSchema2020()); err != nil {
		t.Fatal(err)
	}
	var typed publicapi.WorkflowResource
	if err = json.Unmarshal(body, &typed); err != nil {
		t.Fatal(err)
	}
	first := typed.Stages["r1_check"]
	if first.ResultGate == nil || first.ResultGate.NextStage != "r1_stopped" || first.ResultGate.Equals != "stop" {
		t.Fatal("conditional edge missing from public projection")
	}
}
