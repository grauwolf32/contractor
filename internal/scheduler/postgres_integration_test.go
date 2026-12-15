package scheduler

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/runcost"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/credentials"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/planner"
	plannersession "github.com/grauwolf32/contractor/internal/planner/session"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
	"github.com/grauwolf32/contractor/internal/telemetry"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestPostgresSchedulerRunsPassthroughAndPublishesFrozenOutput(t *testing.T) {
	testPostgresSchedulerPublication(t, schedulerPublicationScenario{})
}

func TestPostgresSchedulerPinsWorkflowStageTimeoutAcrossResume(t *testing.T) {
	testPostgresSchedulerPublication(t, schedulerPublicationScenario{resume: true, stageTimeout: 3600})
}

func TestPostgresSchedulerContinuesManuallyResumedFailedStage(t *testing.T) {
	testPostgresSchedulerPublication(t, schedulerPublicationScenario{resume: true})
}

// A deadlock or statement timeout while publishing a Project output aborts the
// terminal transaction; finalization recovery replays it and publishes the
// output instead of recording a permanent failed receipt.
func TestPostgresSchedulerReplaysTerminalCommitAfterTransientPublicationFailure(t *testing.T) {
	testPostgresSchedulerPublication(t, schedulerPublicationScenario{
		publicationFaults: []string{
			persistencepostgres.SQLStateDeadlockDetected, persistencepostgres.SQLStateQueryCanceled,
		},
	})
}

// A transient failure that never clears stops being replayed: after
// LIM-PRJ-4 counted failures the next replay attempts no publication, records
// one failed result and the Run succeeds (PRJ-R58).
func TestPostgresSchedulerBoundsTerminalCommitReplaysAfterTransientPublicationFailures(t *testing.T) {
	faults := make([]string, 0, maxOutputPublicationFailures)
	for index := range maxOutputPublicationFailures {
		faults = append(faults, []string{
			persistencepostgres.SQLStateDeadlockDetected, persistencepostgres.SQLStateLockNotAvailable,
			persistencepostgres.SQLStateQueryCanceled,
		}[index%3])
	}
	testPostgresSchedulerPublication(t, schedulerPublicationScenario{publicationFaults: faults, exhausted: true})
}

func TestPostgresSchedulerCountsCancelledOutputPublication(t *testing.T) {
	testPostgresSchedulerPublication(t, schedulerPublicationScenario{
		cancelPublication: true, exhausted: true,
	})
}

// Cancel only the terminal transaction. The scheduler still owns the claim
// and has a fresh operation budget to record the aborted publication.
type publicationCancelKey struct{}
type cancelPublicationTrace struct{ attempts int }

func (trace *cancelPublicationTrace) TraceQueryStart(ctx context.Context, _ *pgx.Conn, data pgx.TraceQueryStartData) context.Context {
	cancel, ok := ctx.Value(publicationCancelKey{}).(context.CancelFunc)
	if ok && len(data.Args) > 10 && data.Args[10] == artifacts.LineageProjectOutputPublish {
		trace.attempts++
		cancel()
	}
	return ctx
}
func (*cancelPublicationTrace) TraceQueryEnd(context.Context, *pgx.Conn, pgx.TraceQueryEndData) {}

type cancelPublicationPersistence struct{ *PostgresPersistence }

func (p cancelPublicationPersistence) CommitResultProgression(ctx context.Context, v ResultProgression) error {
	operation, cancel := context.WithCancel(ctx)
	defer cancel()
	return p.PostgresPersistence.CommitResultProgression(context.WithValue(operation, publicationCancelKey{}, cancel), v)
}

type schedulerPublicationScenario struct {
	cancelPublication bool
	stageTimeout      resolved.StageTimeoutSeconds
	resume            bool
	// publicationFaults are SQLSTATEs raised, in order, by the first Project
	// output publication attempts.
	publicationFaults []string
	// exhausted expects the replay after the faults to stop publishing because
	// they reached the bound.
	exhausted bool
}

// installPublicationFaults makes the Nth Project output publication attempt
// raise faults[N-1]. A sequence counts attempts because it is not rolled back
// with the aborted transaction.
func installPublicationFaults(t *testing.T, ctx context.Context, pool *pgxpool.Pool, faults []string) {
	t.Helper()
	cases := make([]string, 0, len(faults))
	for index, code := range faults {
		cases = append(cases, fmt.Sprintf(
			"WHEN %d THEN RAISE EXCEPTION 'injected publication fault' USING ERRCODE = '%s';", index+1, code,
		))
	}
	if _, err := pool.Exec(ctx, `
CREATE SEQUENCE test_project_output_publication_attempts;
CREATE FUNCTION fault_test_project_output_publication()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.lineage_kind = 'project_output_publish' THEN
        CASE nextval('test_project_output_publication_attempts')
        `+strings.Join(cases, "\n        ")+`
        ELSE NULL;
        END CASE;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER fault_test_project_output_publication
BEFORE INSERT ON artifact_lineage
FOR EACH ROW EXECUTE FUNCTION fault_test_project_output_publication()`); err != nil {
		t.Fatal(err)
	}
}

func testPostgresSchedulerPublication(t *testing.T, scenario schedulerPublicationScenario) {
	t.Helper()
	resume := scenario.resume
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	trace := &cancelPublicationTrace{}
	pool := isolatedSchedulerPoolWithOptions(t, ctx, postgrestest.Options{Configure: func(cfg *pgxpool.Config) { cfg.ConnConfig.Tracer = trace }})
	workflow := loadSchedulerWorkflow(t)
	slot := workflow.Outputs["result"]
	slot.ProjectMaterial = new(true)
	workflow.Outputs["result"] = slot
	workflow.StageTimeoutSeconds = scenario.stageTimeout
	for name, stage := range workflow.Stages {
		stage.StageTimeoutSeconds = scenario.stageTimeout
		workflow.Stages[name] = stage
	}
	if resume {
		stage := workflow.Stages[workflow.EntryStage]
		stage.On.Failed = resolved.TransitionAction{Kind: resolved.TransitionFail}
		workflow.Stages[workflow.EntryStage] = stage
	}
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	artifactService := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	projectID := "project-scheduler"
	_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{
		ProjectID: projectID, OwnerID: "user-1", Kind: projectstore.KindProject,
		Name: "Scheduler outputs", IdempotencyKey: "project-scheduler",
		RequestDigest: "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
	})
	if err != nil {
		t.Fatal(err)
	}
	runStore := createSchedulerRunInProject(t, ctx, store, artifactService, workflow, &projectID)
	workerWrite, err := runStore.Write(
		ctx,
		contracts.ArtifactRef{Namespace: "builder", Name: "copied"},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("copied\n")},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	candidate := stageresult.StageContentResult{
		APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "copied",
		Artifacts: map[string]contracts.ArtifactRef{"copied": workerWrite.Ref},
	}

	sessions, err := plannersession.New(store, plannersession.Options{})
	if err != nil {
		t.Fatal(err)
	}
	inspector, err := planner.NewArtifactServiceInspector(artifactService)
	if err != nil {
		t.Fatal(err)
	}
	invoker := &postgresTestWorkerInvoker{result: candidate}
	passthrough, err := planner.NewPassthroughFactory(sessions, invoker, inspector)
	if err != nil {
		t.Fatal(err)
	}
	planners, err := planner.NewRegistry(passthrough)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	clock := staticClock{now: now}
	events := &eventRecorder{}
	allocator := &memoryAllocator{
		workflow: workflow, clock: clock, events: events,
		grants: map[string]controlplane.AllocationGrant{}, pin: pinStageAllocations(store),
	}
	workers := &memoryWorkers{allocator: allocator, workflow: workflow, clock: clock, events: events}
	resolver, _ := NewArtifactServiceResolver(artifactService)
	transactions, _ := NewPostgresPersistence(pool, artifactpgtest.NewStorage(), runcost.ProjectParents)
	workerSelection := workflow.Stages[workflow.EntryStage].ExecutionConfig.Agents["builder"]
	if workerSelection.Credential == nil || workerSelection.LLMGateway == nil {
		t.Fatal("test Worker has no complete credential route")
	}
	credentialProvider, err := credentials.NewStaticProvider([]credentials.StaticEntry{{
		Metadata: resolved.CredentialMetadata{
			Ref:          *workerSelection.Credential,
			LLMGateway:   workerSelection.LLMGateway.Ref,
			Unrestricted: true,
		},
		Token: contracts.NewSecretString("scheduler-test-token"),
	}})
	if err != nil {
		t.Fatal(err)
	}
	sequence := 0
	var persistence AtomicPersistence = transactions
	if scenario.cancelPublication {
		persistence = cancelPublicationPersistence{transactions}
	}
	scheduler, err := New(store, persistence, resolver, allocator, workers, planners, Options{
		PlannerSessions: sessions,
		PollInterval:    time.Second, LeaseScanInterval: time.Second, ClaimDuration: time.Minute, OperationTimeout: 5 * time.Second,
		PlannerTimeout: 20 * time.Second, FinalizationTimeout: 5 * time.Second, AbortTimeout: 5 * time.Second,
		RuntimeTransport: testSchedulerRuntimeTransport(), Credentials: credentialProvider, Clock: clock,
		Inventory: testInventory(), Settings: settingsstore.NewPostgresStore(pool), Reports: telemetry.NewRepository(pool),
		NewID: func(prefix string) (string, error) {
			sequence++
			return prefix + strings.Repeat("x", sequence), nil
		},
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	if err != nil {
		t.Fatal(err)
	}

	expectedAttempts := 1
	if resume {
		invoker.result.Artifacts = map[string]contracts.ArtifactRef{}
		worked, err := scheduler.RunOnce(ctx)
		if err != nil || !worked {
			t.Fatalf("initial failure: %v %v", worked, err)
		}
		failed, err := store.GetRun(ctx, "run-1")
		if err != nil || failed.State != runstore.RunFailed {
			t.Fatalf("expected failed Run: %+v %v", failed, err)
		}
		source, err := store.ResumableStage(ctx, "user-1", "run-1")
		if err != nil || source == nil {
			t.Fatalf("continuation capability: %v %v", source, err)
		}
		if _, err := store.ResumeFailedRun(ctx, "user-1", "run-1", *source, "manual-continuation"); err != nil {
			t.Fatal(err)
		}
		invoker.result = candidate
		expectedAttempts = 2
	}
	if len(scenario.publicationFaults) > 0 {
		installPublicationFaults(t, ctx, pool, scenario.publicationFaults)
	}
	failures := len(scenario.publicationFaults)
	if scenario.cancelPublication {
		failures = maxOutputPublicationFailures
	}
	for index := range failures {
		code := "cancellation"
		worked, err := scheduler.RunOnce(ctx)
		matched := errors.Is(err, context.Canceled)
		if !scenario.cancelPublication {
			code = scenario.publicationFaults[index]
			matched = persistencepostgres.SQLState(err) == code
		}
		if !worked || !matched || !errors.Is(err, errTransientOutputPublication) {
			t.Fatalf("RunOnce with injected %s = (%v, %v)", code, worked, err)
		}
		run, err := store.GetRun(ctx, "run-1")
		if err != nil || run.State != runstore.RunRunning || run.SchedulerClaim != nil {
			t.Fatalf("Run after injected %s = (%+v, %v)", code, run, err)
		}
		executions, err := store.ListStageExecutions(ctx, "run-1")
		if err != nil || len(executions) != expectedAttempts ||
			executions[len(executions)-1].State != runstore.StageFinalizing {
			t.Fatalf("StageExecutions after injected %s = (%+v, %v)", code, executions, err)
		}
		if receipts, err := store.ListRunOutputPublications(ctx, "run-1"); err != nil || len(receipts) != 0 {
			t.Fatalf("publication receipts after injected %s = (%+v, %v)", code, receipts, err)
		}
		// The aborted terminal transaction recorded nothing; the Scheduler
		// counted the failure on its own, exactly once.
		failures, err := store.StageOutputPublicationFailures(ctx, "run-1", executions[len(executions)-1].StageExecutionID)
		if err != nil || failures != index+1 {
			t.Fatalf("counted publication failures after injected %s = (%d, %v)", code, failures, err)
		}
	}
	worked, err := scheduler.RunOnce(ctx)
	if err != nil || !worked {
		t.Fatalf("RunOnce = (%v, %v)", worked, err)
	}
	run, err := store.GetRun(ctx, "run-1")
	if err != nil || run.State != runstore.RunSucceeded {
		t.Fatalf("Run = (%+v, %v)", run, err)
	}
	publications, err := store.ListRunOutputPublications(ctx, "run-1")
	if scenario.exhausted {
		requireExhaustedPublication(t, ctx, pool, artifactService, projectID, failures, trace.attempts, publications, err)
	} else {
		requirePublishedOutput(t, ctx, store, artifactService, projectID, publications, err)
	}
	executions, err := store.ListStageExecutions(ctx, "run-1")
	if err != nil || len(executions) != expectedAttempts || executions[len(executions)-1].State != runstore.StageSucceeded ||
		executions[len(executions)-1].PlannerSessionID == nil || executions[len(executions)-1].AcceptedResult == nil {
		t.Fatalf("StageExecutions = (%+v, %v)", executions, err)
	}
	for index, execution := range executions {
		storedStage, decodeErr := resolved.DecodeResolvedStageSnapshot(execution.StageSpecSnapshot)
		if decodeErr != nil || storedStage.StageTimeoutSeconds != scenario.stageTimeout || execution.AdmittedAt == nil {
			t.Fatalf("persisted Stage allowance/admission = %+v: %v", storedStage.StageTimeoutSeconds, decodeErr)
		}
		want := execution.AdmittedAt.Add(scenario.stageTimeout.Duration(20 * time.Second))
		if len(invoker.deadlines) <= index || !invoker.deadlines[index].Equal(want) {
			t.Fatalf("dispatch deadline = %v, want %v", invoker.deadlines, want)
		}
	}
	releasable, err := store.ListTerminalStageExecutionsWithAllocations(ctx, nil)
	if err != nil || len(releasable) != 0 {
		t.Fatalf("completed allocation remained in recovery query = (%+v, %v)", releasable, err)
	}
	allocations, err := store.ListStageAllocations(ctx, executions[0].StageExecutionID)
	if err != nil || len(allocations) != 1 || allocations[0].ReleaseAttemptedAt == nil ||
		allocations[0].ReleaseCompletedAt == nil {
		t.Fatalf("durable allocation release marker = (%+v, %v)", allocations, err)
	}
	output, err := runStore.Read(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"})
	if err != nil || string(output.Payload.Data) != "copied\n" || output.Payload.MediaType != "text/plain" {
		t.Fatalf("output = (%+v, %v)", output, err)
	}
	// The terminal Run's output stays frozen at its bound revision: a binding
	// from another revision is refused, and the bound source replays it
	// without a second revision (ART-R90).
	input, err := runStore.Metadata(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "source"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bindOutput(ctx, artifactService, "run-1", "result", input.Ref); !errors.Is(err, artifacts.ErrArtifactConflict) ||
		!errors.Is(err, errInvalidRunState) {
		t.Fatalf("frozen output rebind error = %v", err)
	}
	if replayed, err := bindOutput(ctx, artifactService, "run-1", "result", workerWrite.Ref); err != nil ||
		!replayed.TargetRef.SameExact(output.Ref) {
		t.Fatalf("frozen output replay = (%+v, %v), want %+v", replayed.TargetRef, err, output.Ref)
	}
	if metadata, err := runStore.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"}); err != nil ||
		!metadata.Frozen || !metadata.Ref.SameExact(output.Ref) {
		t.Fatalf("frozen output = (%+v, %v), want %+v", metadata, err, output.Ref)
	}
	// Each replay of the terminal commit reissues the same idempotent
	// finalization; the Planner and preparation never run again.
	expectedFinalizations := 1 + failures
	if invoker.calls != expectedAttempts || workers.prepareCalls != expectedAttempts ||
		workers.finalizeCalls != expectedFinalizations || workers.releaseCalls != expectedAttempts {
		t.Fatalf("semantic/lifecycle calls = invoker:%d workers:(%d,%d,%d)",
			invoker.calls, workers.prepareCalls, workers.finalizeCalls, workers.releaseCalls)
	}
}

func requirePublishedOutput(
	t *testing.T,
	ctx context.Context,
	store *runstore.PostgresStore,
	artifactService *artifacts.Service,
	projectID string,
	publications []runstore.RunOutputPublication,
	err error,
) {
	t.Helper()
	if err != nil || len(publications) != 1 ||
		publications[0].Status != runstore.OutputPublicationPublished ||
		publications[0].Source.Revision == nil || publications[0].Target == nil {
		t.Fatalf("Project output publications = (%+v, %v)", publications, err)
	}
	replayed, created, err := store.RecordRunOutputPublication(
		ctx, runstore.RecordRunOutputPublicationParams{
			RunID: "run-1", ProjectID: projectID, OutputName: publications[0].OutputName,
			Status: publications[0].Status, Source: publications[0].Source,
			Target: publications[0].Target,
		},
	)
	if err != nil || created || replayed.Target == nil ||
		*replayed.Target.Revision != *publications[0].Target.Revision {
		t.Fatalf("publication receipt replay = (%+v, created=%t, %v)", replayed, created, err)
	}
	projectArtifacts, _ := artifactService.Project(projectID)
	published, err := projectArtifacts.Read(ctx, *publications[0].Target)
	if err != nil || string(published.Payload.Data) != "copied\n" {
		t.Fatalf("published Project output = (%q, %v)", published.Payload.Data, err)
	}
}

// requireExhaustedPublication checks the replay that ends at the bound: one
// failed result, no Project output, and no publication attempt after the
// counted faults.
func requireExhaustedPublication(
	t *testing.T,
	ctx context.Context,
	pool *pgxpool.Pool,
	artifactService *artifacts.Service,
	projectID string,
	faults, cancellations int,
	publications []runstore.RunOutputPublication,
	err error,
) {
	t.Helper()
	if err != nil || len(publications) != 1 ||
		publications[0].Status != runstore.OutputPublicationFailed ||
		publications[0].ErrorCode != "publication_attempts_exhausted" || publications[0].ErrorMessage == "" ||
		publications[0].Source.Revision == nil || publications[0].Target != nil {
		t.Fatalf("exhausted Project output publications = (%+v, %v)", publications, err)
	}
	projectArtifacts, _ := artifactService.Project(projectID)
	if _, err := projectArtifacts.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"}); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("exhausted publication created a Project output: %v", err)
	}
	if cancellations > 0 {
		if cancellations != faults {
			t.Fatalf("saw %d cancelled attempts, want %d", cancellations, faults)
		}
		return
	}
	var attempts int
	if err := pool.QueryRow(ctx, `SELECT last_value FROM test_project_output_publication_attempts`).Scan(&attempts); err != nil || attempts != faults {
		t.Fatalf("publication attempts = (%d, %v), want only the %d faulted ones", attempts, err, faults)
	}
}

func TestPostgresProjectOutputPublicationRaceKeepsBothRunsSucceeded(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	projectID := "project-publication-race"
	_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{
		ProjectID: projectID, OwnerID: "user-1", Kind: projectstore.KindProject,
		Name: "Publication race", IdempotencyKey: "project-publication-race",
		RequestDigest: "sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
	})
	if err != nil {
		t.Fatal(err)
	}
	service := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	for _, runID := range []string{"run-publication-a", "run-publication-b"} {
		createBoundProjectRunOutput(t, ctx, pool, service, runID, projectID, "result", runID+"\n")
		store, _ := service.Run(runID)
		for name, media := range map[string]string{"patch": "text/x-diff", "manifest": "application/json", "checkpoint": contracts.OverlayMediaType} {
			payload := []byte("{}")
			if name == "patch" {
				payload = []byte("+ " + runID)
			}
			written, err := store.Write(ctx, contracts.ArtifactRef{Namespace: "worker", Name: name}, artifacts.Payload{MediaType: media, Data: payload}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := bindOutput(ctx, service, runID, name, written.Ref); err != nil {
				t.Fatal(err)
			}
		}
	}

	contractsByName := map[string]resolved.ArtifactSlot{
		"patch":      {Required: true, ProjectMaterial: new(true), MediaTypes: []string{"text/x-diff"}},
		"manifest":   {Required: true, MediaTypes: []string{"application/json"}},
		"checkpoint": {Required: true, Primary: true, ProjectMaterial: new(false), MediaTypes: []string{contracts.OverlayMediaType}},
		"result":     {Required: true, Primary: true, ProjectMaterial: new(true), MediaTypes: []string{"text/plain"}},
		"optional":   {Required: false, ProjectMaterial: new(true), MediaTypes: []string{"text/plain"}},
	}
	start := make(chan struct{})
	errorsFound := make(chan error, 2)
	var wait sync.WaitGroup
	for _, runID := range []string{"run-publication-a", "run-publication-b"} {
		wait.Add(1)
		go func(runID string) {
			defer wait.Done()
			<-start
			errorsFound <- persistencepostgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
				if _, err := runstore.NewPostgresTxStore(tx, artifactpgtest.NewStorage()).LockRunState(ctx, runID, runstore.RunRunning); err != nil {
					return err
				}
				return commitTerminalRun(
					ctx, tx, runstore.NewPostgresStore(tx, artifactpgtest.NewStorage()), runID, contractsByName,
					StageProgression{
						TerminalRunState: runstore.RunSucceeded,
						RunReason:        runstore.Reason{Code: "workflow_succeeded"},
					}, 0, artifactpgtest.NewStorage(),
				)
			})
		}(runID)
	}
	close(start)
	wait.Wait()
	close(errorsFound)
	for err := range errorsFound {
		if err != nil {
			t.Fatalf("concurrent terminal commit: %v", err)
		}
	}

	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	statusCounts := map[string]map[runstore.OutputPublicationStatus]int{"result": {}, "patch": {}}
	for _, runID := range []string{"run-publication-a", "run-publication-b"} {
		run, err := store.GetRun(ctx, runID)
		if err != nil || run.State != runstore.RunSucceeded {
			t.Fatalf("Run %s after publication race = (%+v, %v)", runID, run, err)
		}
		receipts, err := store.ListRunOutputPublications(ctx, runID)
		if err != nil || len(receipts) != 2 {
			t.Fatalf("Run %s receipts = (%+v, %v)", runID, receipts, err)
		}
		for _, r := range receipts {
			if statusCounts[r.Source.Name] == nil || r.Source.Revision == nil {
				t.Fatalf("unexpected publication %+v", r)
			}
			statusCounts[r.Source.Name][r.Status]++
		}
		local, _ := service.Run(runID)
		for name, slot := range contractsByName {
			if !slot.Required {
				continue
			}
			meta, err := local.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: name})
			if err != nil || !meta.Frozen || meta.Ref.Revision == nil {
				t.Fatalf("missing frozen output %s: %v", name, err)
			}
		}
	}
	project, _ := service.Project(projectID)
	for name, counts := range statusCounts {
		if counts[runstore.OutputPublicationPublished] != 1 || counts[runstore.OutputPublicationAlreadyPresent] != 1 {
			t.Fatalf("publication race for %s: %v", name, counts)
		}
		versions, err := project.ListVersions(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: name}, artifacts.VersionPageQuery{Limit: 10})
		if err != nil || len(versions) != 1 {
			t.Fatalf("project revisions for %s: %v %v", name, versions, err)
		}
	}
	for _, name := range []string{"checkpoint", "manifest", "optional"} {
		if _, err := project.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: name}); !errors.Is(err, artifacts.ErrArtifactNotFound) {
			t.Fatalf("unexpected destination %s: %v", name, err)
		}
	}
	if _, err := project.Write(ctx, contracts.ArtifactRef{Namespace: "uploads", Name: "manifest"}, artifacts.Payload{MediaType: "application/json", Data: []byte("{}")}, nil); err != nil {
		t.Fatalf("independent identical upload: %v", err)
	}
}

type publicationLookupTx struct {
	pgx.Tx
	names []string
}

func (tx *publicationLookupTx) QueryRow(ctx context.Context, query string, args ...any) pgx.Row {
	if len(args) == 5 && args[2] == "outputs" {
		tx.names = append(tx.names, args[3].(string))
	}
	return tx.Tx.QueryRow(ctx, query, args...)
}

func TestPostgresProjectOutputPublicationOnlyLooksUpEligibleSlots(t *testing.T) {
	ctx := t.Context()
	pool := isolatedSchedulerPool(t, ctx)
	storage := artifactpgtest.NewStorage()
	const projectID = "project-material-lookup"
	if _, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{ProjectID: projectID, OwnerID: "user-1", Kind: projectstore.KindProject, Name: "Lookups", IdempotencyKey: "lookups", RequestDigest: "sha256:" + strings.Repeat("a", 64)}); err != nil {
		t.Fatal(err)
	}
	const runID = "run-material-lookup"
	service := artifacts.NewService(storage.Repository(pool))
	createBoundProjectRunOutput(t, ctx, pool, service, runID, projectID, "result", "document")
	if err := freezeOutputs(ctx, service, runID); err != nil {
		t.Fatal(err)
	}
	workflow := loadSchedulerWorkflow(t)
	stage := workflow.Stages[workflow.EntryStage]
	for i := range 127 {
		name := fmt.Sprintf("private-%03d", i)
		workflow.Outputs[name] = resolved.ArtifactSlot{MediaTypes: []string{"text/plain"}}
		stage.Result.Artifacts[name] = resolved.ArtifactSlot{MediaTypes: []string{"text/plain"}, From: &resolved.ArtifactBinding{Namespace: "builder", Name: name}}
		stage.WorkflowOutputs[name] = name
	}
	marked := workflow.Outputs["result"]
	marked.ProjectMaterial = new(true)
	workflow.Outputs["result"] = marked
	if err := resolved.ValidateWorkflowGraph(workflow); err != nil {
		t.Fatal(err)
	}
	for _, failures := range []int{0, maxOutputPublicationFailures} {
		func() {
			raw, err := pool.Begin(ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Rollback(ctx)
			tx := &publicationLookupTx{Tx: raw}
			if err := publishProjectOutputs(ctx, tx, runID, workflow.Outputs, failures, storage); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(tx.names, []string{"result"}) {
				t.Fatalf("metadata lookups = %v", tx.names)
			}
			receipts, err := runstore.NewPostgresStore(tx, storage).ListRunOutputPublications(ctx, runID)
			if err != nil || len(receipts) != 1 || receipts[0].Source.Name != "result" || (receipts[0].Status == runstore.OutputPublicationPublished) != (failures == 0) {
				t.Fatalf("outcomes: %+v %v", receipts, err)
			}
		}()
	}
}

func TestPostgresProjectOutputPublicationRollsBackWithTerminalTransactionAndRetries(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	projectID := "project-publication-retry"
	_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{
		ProjectID: projectID, OwnerID: "user-1", Kind: projectstore.KindProject,
		Name: "Publication retry", IdempotencyKey: "project-publication-retry",
		RequestDigest: "sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
	})
	if err != nil {
		t.Fatal(err)
	}
	service := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	runID := "run-publication-retry"
	createBoundProjectRunOutput(t, ctx, pool, service, runID, projectID, "result", "retry\n")
	contractsByName := map[string]resolved.ArtifactSlot{
		"result": {Required: true, ProjectMaterial: new(true), MediaTypes: []string{"text/plain"}},
	}
	progression := StageProgression{
		TerminalRunState: runstore.RunSucceeded,
		RunReason:        runstore.Reason{Code: "workflow_succeeded"},
	}
	simulatedCrash := errors.New("simulated crash before terminal commit acknowledgement")
	err = persistencepostgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		if _, err := runstore.NewPostgresTxStore(tx, artifactpgtest.NewStorage()).LockRunState(ctx, runID, runstore.RunRunning); err != nil {
			return err
		}
		if err := commitTerminalRun(
			ctx, tx, runstore.NewPostgresStore(tx, artifactpgtest.NewStorage()), runID, contractsByName, progression, 0, artifactpgtest.NewStorage(),
		); err != nil {
			return err
		}
		return simulatedCrash
	})
	if !errors.Is(err, simulatedCrash) {
		t.Fatalf("simulated terminal transaction failure = %v", err)
	}
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	if run, err := store.GetRun(ctx, runID); err != nil || run.State != runstore.RunRunning {
		t.Fatalf("rolled-back Run = (%+v, %v)", run, err)
	}
	if receipts, err := store.ListRunOutputPublications(ctx, runID); err != nil || len(receipts) != 0 {
		t.Fatalf("rolled-back receipts = (%+v, %v)", receipts, err)
	}
	project, _ := service.Project(projectID)
	if _, err := project.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"}); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("rolled-back Project output error = %v", err)
	}

	err = persistencepostgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		if _, err := runstore.NewPostgresTxStore(tx, artifactpgtest.NewStorage()).LockRunState(ctx, runID, runstore.RunRunning); err != nil {
			return err
		}
		return commitTerminalRun(
			ctx, tx, runstore.NewPostgresStore(tx, artifactpgtest.NewStorage()), runID, contractsByName, progression, 0, artifactpgtest.NewStorage(),
		)
	})
	if err != nil {
		t.Fatalf("retry terminal transaction: %v", err)
	}
	if run, err := store.GetRun(ctx, runID); err != nil || run.State != runstore.RunSucceeded {
		t.Fatalf("retried Run = (%+v, %v)", run, err)
	}
	receipts, err := store.ListRunOutputPublications(ctx, runID)
	if err != nil || len(receipts) != 1 || receipts[0].Status != runstore.OutputPublicationPublished {
		t.Fatalf("retried receipts = (%+v, %v)", receipts, err)
	}
	versions, err := project.ListVersions(
		ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"},
		artifacts.VersionPageQuery{Limit: 10},
	)
	if err != nil || len(versions) != 1 {
		t.Fatalf("retried Project revisions = (%+v, %v)", versions, err)
	}
}

func TestPostgresProjectOutputPublicationFailureDoesNotChangeRunSuccess(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	projectID := "project-publication-failure"
	_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{
		ProjectID: projectID, OwnerID: "user-1", Kind: projectstore.KindProject,
		Name: "Publication failure", IdempotencyKey: "project-publication-failure",
		RequestDigest: "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
	})
	if err != nil {
		t.Fatal(err)
	}
	service := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	runID := "run-publication-failure"
	createBoundProjectRunOutput(t, ctx, pool, service, runID, projectID, "result", "failure\n")
	if _, err := pool.Exec(ctx, `
CREATE FUNCTION reject_test_project_output_publication()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.lineage_kind = 'project_output_publish' THEN
        RAISE EXCEPTION 'forced publication failure' USING ERRCODE = 'raise_exception';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER reject_test_project_output_publication
BEFORE INSERT ON artifact_lineage
FOR EACH ROW EXECUTE FUNCTION reject_test_project_output_publication()`); err != nil {
		t.Fatal(err)
	}
	contractsByName := map[string]resolved.ArtifactSlot{
		"result": {Required: true, ProjectMaterial: new(true), MediaTypes: []string{"text/plain"}},
	}
	err = persistencepostgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		if _, err := runstore.NewPostgresTxStore(tx, artifactpgtest.NewStorage()).LockRunState(ctx, runID, runstore.RunRunning); err != nil {
			return err
		}
		return commitTerminalRun(
			ctx, tx, runstore.NewPostgresStore(tx, artifactpgtest.NewStorage()), runID, contractsByName,
			StageProgression{
				TerminalRunState: runstore.RunSucceeded,
				RunReason:        runstore.Reason{Code: "workflow_succeeded"},
			}, 0, artifactpgtest.NewStorage(),
		)
	})
	if err != nil {
		t.Fatalf("terminal success with failed publication: %v", err)
	}
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	if run, err := store.GetRun(ctx, runID); err != nil || run.State != runstore.RunSucceeded {
		t.Fatalf("Run after publication failure = (%+v, %v)", run, err)
	}
	receipts, err := store.ListRunOutputPublications(ctx, runID)
	if err != nil || len(receipts) != 1 || receipts[0].Status != runstore.OutputPublicationFailed ||
		receipts[0].ErrorCode != "publication_failed" || receipts[0].ErrorMessage == "" {
		t.Fatalf("failed publication receipt = (%+v, %v)", receipts, err)
	}
	project, _ := service.Project(projectID)
	if _, err := project.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"}); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("failed publication created Project output: %v", err)
	}
}

// Definite rejections are not transient: a deleting Project and a missing
// exact source each record one failed receipt, the Run still succeeds and a
// replay of the same publication keeps that single receipt.
func TestPostgresProjectOutputPublicationRecordsPermanentFailureOnce(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	service := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	contractsByName := map[string]resolved.ArtifactSlot{
		"result": {Required: true, ProjectMaterial: new(true), MediaTypes: []string{"text/plain"}},
	}
	projects := projectstore.NewPostgresStore(pool)
	createProject := func(projectID, digest string) projectstore.Project {
		t.Helper()
		project, _, err := projects.Create(ctx, projectstore.CreateParams{
			ProjectID: projectID, OwnerID: "user-1", Kind: projectstore.KindProject,
			Name: projectID, IdempotencyKey: projectID, RequestDigest: "sha256:" + strings.Repeat(digest, 64),
		})
		if err != nil {
			t.Fatal(err)
		}
		return project
	}
	singleFailedReceipt := func(runID, code string) {
		t.Helper()
		var rows int
		if err := pool.QueryRow(ctx,
			`SELECT count(*) FROM workflow_run_output_publications WHERE run_id = $1`, runID,
		).Scan(&rows); err != nil || rows != 1 {
			t.Fatalf("Run %s publication receipt rows = (%d, %v)", runID, rows, err)
		}
		receipts, err := store.ListRunOutputPublications(ctx, runID)
		if err != nil || len(receipts) != 1 || receipts[0].Status != runstore.OutputPublicationFailed ||
			receipts[0].ErrorCode != code || receipts[0].ErrorMessage == "" || receipts[0].Target != nil {
			t.Fatalf("Run %s failed receipt = (%+v, %v)", runID, receipts, err)
		}
	}

	// The Project starts deleting after the Run reached its terminal commit.
	deleting := createProject("project-publication-deleting", "1")
	createBoundProjectRunOutput(
		t, ctx, pool, service, "run-publication-deleting", deleting.ProjectID, "result", "deleting\n",
	)
	if _, _, err := projects.BeginDeletion(ctx, projectstore.BeginDeletionParams{
		OwnerID: "user-1", ProjectID: deleting.ProjectID, ExpectedRevision: deleting.Revision,
	}); err != nil {
		t.Fatal(err)
	}
	err := persistencepostgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		if _, err := runstore.NewPostgresTxStore(tx, artifactpgtest.NewStorage()).LockRunState(ctx, "run-publication-deleting", runstore.RunRunning); err != nil {
			return err
		}
		return commitTerminalRun(
			ctx, tx, runstore.NewPostgresStore(tx, artifactpgtest.NewStorage()), "run-publication-deleting", contractsByName,
			StageProgression{
				TerminalRunState: runstore.RunSucceeded,
				RunReason:        runstore.Reason{Code: "workflow_succeeded"},
			}, 0, artifactpgtest.NewStorage(),
		)
	})
	if err != nil {
		t.Fatalf("terminal success with deleting Project: %v", err)
	}
	if run, err := store.GetRun(ctx, "run-publication-deleting"); err != nil || run.State != runstore.RunSucceeded {
		t.Fatalf("Run with deleting Project = (%+v, %v)", run, err)
	}
	singleFailedReceipt("run-publication-deleting", "project_unavailable")

	// The exact source is no frozen Run output, so publication cannot select
	// it; replaying the same publication keeps the one recorded failure.
	createProject("project-publication-missing", "2")
	source := createBoundProjectRunOutput(
		t, ctx, pool, service, "run-publication-missing", "project-publication-missing", "result", "missing\n",
	)
	for attempt := 0; attempt < 2; attempt++ {
		if err := persistencepostgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
			return publishOneProjectOutput(
				ctx, tx, "run-publication-missing", "project-publication-missing", "result", source, artifactpgtest.NewStorage(),
			)
		}); err != nil {
			t.Fatalf("publication attempt %d with missing source: %v", attempt+1, err)
		}
		singleFailedReceipt("run-publication-missing", "source_unavailable")
	}
	project, _ := service.Project("project-publication-missing")
	if _, err := project.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"}); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("missing-source publication created Project output: %v", err)
	}
}

func TestPostgresAcceptanceRollsBackStageAndOutputWhenRunCASLoses(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	fixture := createFinalizingFixture(t, ctx, pool)
	if _, err := fixture.store.RequestRunCancellation(ctx, "run-1", runstore.WorkflowRunCancellation{
		Code: runstore.CancellationUserRequested, RequestedAt: time.Now(),
	}); err != nil {
		t.Fatal(err)
	}

	err := fixture.persistence.CommitResultProgression(fixtureClaim(t, ctx, fixture.persistence.pool, "run-1"), ResultProgression{
		RunID: "run-1", StageExecutionID: fixture.executionID, Result: fixture.result,
		WorkflowOutputs: fixture.workflow.Stages["copy"].WorkflowOutputs,
		OutputContracts: fixture.workflow.Outputs,
		Progression:     terminalSuccessProgression("run-1", fixture.executionID),
	})
	if !errors.Is(err, runstore.ErrConflict) {
		t.Fatalf("acceptance error = %v, want Run CAS conflict", err)
	}
	execution, err := fixture.store.GetStageExecution(ctx, fixture.executionID)
	if err != nil || execution.State != runstore.StageFinalizing || execution.AcceptedResult != nil {
		t.Fatalf("rolled back Stage = (%+v, %v)", execution, err)
	}
	runStore, _ := fixture.artifacts.Run("run-1")
	outputs := "outputs"
	outputPage, err := runStore.ListRefs(ctx, artifacts.RefPageQuery{Namespace: &outputs, Limit: 10})
	listed := outputPage.Refs
	if err != nil || len(listed) != 0 {
		t.Fatalf("rolled back outputs = (%+v, %v)", listed, err)
	}
	run, err := fixture.store.GetRun(ctx, "run-1")
	if err != nil || run.State != runstore.RunCancelling {
		t.Fatalf("winning Run state = (%+v, %v)", run, err)
	}
	if err := fixture.persistence.AcceptResultDuringCancellation(fixtureClaim(t, ctx, fixture.persistence.pool, "run-1"), "run-1", fixture.executionID, fixture.result); err != nil {
		t.Fatalf("accept finalizing result for audit: %v", err)
	}
	execution, err = fixture.store.GetStageExecution(ctx, fixture.executionID)
	run, runErr := fixture.store.GetRun(ctx, "run-1")
	outputPage, listErr := runStore.ListRefs(ctx, artifacts.RefPageQuery{Namespace: &outputs, Limit: 10})
	listed = outputPage.Refs
	if err != nil || runErr != nil || listErr != nil || execution.State != runstore.StageSucceeded ||
		execution.AcceptedResult == nil || run.State != runstore.RunCancelled || len(listed) != 0 {
		t.Fatalf("audit-only acceptance = stage:(%+v,%v) run:(%+v,%v) outputs:(%v,%v)",
			execution, err, run, runErr, listed, listErr)
	}
}

func TestPostgresQueuePauseAllowsTerminalResultCommit(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	fixture := createFinalizingFixture(t, ctx, pool)
	control, err := fixture.store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{
		OwnerID: "user-1", ExpectedRevision: 0, Paused: true,
	})
	if err != nil || !control.Paused {
		t.Fatalf("pause owner Queue = (%+v, %v)", control, err)
	}

	err = fixture.persistence.CommitResultProgression(fixtureClaim(t, ctx, fixture.persistence.pool, "run-1"), ResultProgression{
		RunID: "run-1", StageExecutionID: fixture.executionID, Result: fixture.result,
		WorkflowOutputs: fixture.workflow.Stages["copy"].WorkflowOutputs,
		OutputContracts: fixture.workflow.Outputs,
		Progression:     terminalSuccessProgression("run-1", fixture.executionID),
	})
	if err != nil {
		t.Fatalf("terminal result commit while Queue paused: %v", err)
	}
	run, err := fixture.store.GetRun(ctx, "run-1")
	if err != nil || run.State != runstore.RunSucceeded {
		t.Fatalf("terminal Run while Queue paused = (%+v, %v)", run, err)
	}
}

func TestPostgresOutputCommitUsesCandidateRevisionAfterBindingAdvances(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	fixture := createFinalizingFixture(t, ctx, pool)
	runArtifacts, err := fixture.artifacts.Run("run-1")
	if err != nil {
		t.Fatal(err)
	}
	selected := fixture.result.Artifacts["copied"]
	advanced, err := runArtifacts.Write(
		ctx,
		contracts.ArtifactRef{Namespace: selected.Namespace, Name: selected.Name},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("advanced binding\n")},
		selected.Revision,
	)
	if err != nil {
		t.Fatal(err)
	}
	if advanced.Ref.Revision == nil || selected.Revision == nil || *advanced.Ref.Revision == *selected.Revision {
		t.Fatalf("binding did not advance: selected=%+v advanced=%+v", selected, advanced.Ref)
	}

	err = fixture.persistence.CommitResultProgression(fixtureClaim(t, ctx, fixture.persistence.pool, "run-1"), ResultProgression{
		RunID: "run-1", StageExecutionID: fixture.executionID, Result: fixture.result,
		WorkflowOutputs: fixture.workflow.Stages["copy"].WorkflowOutputs,
		OutputContracts: fixture.workflow.Outputs,
		Progression:     terminalSuccessProgression("run-1", fixture.executionID),
	})
	if err != nil {
		t.Fatal(err)
	}
	output, err := runArtifacts.Read(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"})
	if err != nil || string(output.Payload.Data) != "copied\n" {
		t.Fatalf("output substituted current binding: payload=%q error=%v", output.Payload.Data, err)
	}
}

func TestPostgresCancelAndSuccessRaceSerializesOnRunRow(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	fixture := createFinalizingFixture(t, ctx, pool)
	claimContext := fixtureClaim(t, ctx, pool, "run-1")

	start := make(chan struct{})
	var wait sync.WaitGroup
	wait.Add(2)
	acceptanceResult := make(chan error, 1)
	cancellationResult := make(chan struct {
		run runstore.WorkflowRun
		err error
	}, 1)
	go func() {
		defer wait.Done()
		<-start
		acceptanceResult <- fixture.persistence.CommitResultProgression(claimContext, ResultProgression{
			RunID: "run-1", StageExecutionID: fixture.executionID, Result: fixture.result,
			WorkflowOutputs: fixture.workflow.Stages["copy"].WorkflowOutputs,
			OutputContracts: fixture.workflow.Outputs,
			Progression:     terminalSuccessProgression("run-1", fixture.executionID),
		})
	}()
	go func() {
		defer wait.Done()
		<-start
		run, err := fixture.store.RequestRunCancellation(ctx, "run-1", runstore.WorkflowRunCancellation{
			Code: runstore.CancellationUserRequested, RequestedAt: time.Now(),
		})
		cancellationResult <- struct {
			run runstore.WorkflowRun
			err error
		}{run: run, err: err}
	}()
	close(start)
	wait.Wait()
	acceptErr := <-acceptanceResult
	cancelResult := <-cancellationResult
	if cancelResult.err != nil {
		t.Fatalf("cancel race error: %v", cancelResult.err)
	}

	run, err := fixture.store.GetRun(ctx, "run-1")
	if err != nil {
		t.Fatal(err)
	}
	runArtifacts, _ := fixture.artifacts.Run("run-1")
	outputs := "outputs"
	outputPage, err := runArtifacts.ListRefs(ctx, artifacts.RefPageQuery{Namespace: &outputs, Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	listed := outputPage.Refs
	switch run.State {
	case runstore.RunSucceeded:
		if acceptErr != nil || cancelResult.run.State != runstore.RunSucceeded || len(listed) != 1 {
			t.Fatalf("success won race: accept=%v cancel=%+v outputs=%v", acceptErr, cancelResult, listed)
		}
	case runstore.RunCancelling:
		if !errors.Is(acceptErr, runstore.ErrConflict) || cancelResult.run.State != runstore.RunCancelling || len(listed) != 0 {
			t.Fatalf("cancel won race: accept=%v cancel=%+v outputs=%v", acceptErr, cancelResult, listed)
		}
		if err := fixture.persistence.AcceptResultDuringCancellation(fixtureClaim(t, ctx, fixture.persistence.pool, "run-1"), "run-1", fixture.executionID, fixture.result); err != nil {
			t.Fatalf("finish cancellation winner: %v", err)
		}
		finished, err := fixture.store.GetRun(ctx, "run-1")
		if err != nil || finished.State != runstore.RunCancelled {
			t.Fatalf("finished cancellation winner = (%+v, %v)", finished, err)
		}
	default:
		t.Fatalf("unexpected race winner state %q", run.State)
	}
}

func TestPostgresRetryProgressionAtomicallyCreatesFreshAttempt(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	workflow := loadSchedulerWorkflow(t)
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	artifactService := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	runArtifacts := createSchedulerRun(t, ctx, store, artifactService, workflow)
	persistence, err := NewPostgresPersistence(pool, artifactpgtest.NewStorage(), runcost.ProjectParents)
	if err != nil {
		t.Fatal(err)
	}
	stage := workflow.Stages[workflow.EntryStage]
	stageJSON, err := json.Marshal(stage)
	if err != nil {
		t.Fatal(err)
	}
	original, err := runArtifacts.Read(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "source"})
	if err != nil {
		t.Fatal(err)
	}
	sourceID := "stage-retry-1"
	control, err := store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{
		OwnerID: "user-1", ExpectedRevision: 0, Paused: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = persistence.CreateStageWithContext(fixtureClaim(t, ctx, pool, "run-1"), runstore.CreateStageExecutionParams{
		LaneClass:        resolved.LaneClassModel,
		StageExecutionID: sourceID, RunID: "run-1", StageName: workflow.EntryStage, Attempt: 1,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageJSON,
		StageContextSchemaVersion: contracts.APIVersion,
		StageContext: runstore.StageContextSnapshot{
			Parameters: map[string]string{"objective": "copy exactly"},
			Artifacts: map[string]runstore.PinnedContextArtifact{
				"source": {Required: true, Artifact: &original.Ref},
			},
		},
	}, []ContextPin{{Name: "source", Ref: original.Ref}})
	if !errors.Is(err, runstore.ErrQueuePaused) {
		t.Fatalf("initial Stage admission while Queue paused = %v", err)
	}
	if executions, listErr := store.ListStageExecutions(ctx, "run-1"); listErr != nil || len(executions) != 0 {
		t.Fatalf("paused initial Stage mutation = (%+v, %v)", executions, listErr)
	}
	control, err = store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{
		OwnerID: "user-1", ExpectedRevision: control.Revision, Paused: false,
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = persistence.CreateStageWithContext(fixtureClaim(t, ctx, pool, "run-1"), runstore.CreateStageExecutionParams{
		LaneClass:        resolved.LaneClassModel,
		StageExecutionID: sourceID, RunID: "run-1", StageName: workflow.EntryStage, Attempt: 1,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageJSON,
		StageContextSchemaVersion: contracts.APIVersion,
		StageContext: runstore.StageContextSnapshot{
			Parameters: map[string]string{"objective": "copy exactly"},
			Artifacts: map[string]runstore.PinnedContextArtifact{
				"source": {Required: true, Artifact: &original.Ref},
			},
		},
	}, []ContextPin{{Name: "source", Ref: original.Ref}})
	if err != nil {
		t.Fatal(err)
	}
	termination := runstore.StageTermination{
		Outcome: runstore.TerminationInterrupted,
		Code:    "runtime_unavailable", Message: "runtime unavailable", Retryable: true,
		Phase: runstore.TerminationPreparing, OccurredAt: time.Now().UTC(),
	}
	if err := store.EnterAborting(ctx, runstore.EnterAbortingParams{
		StageExecutionID: sourceID, ExpectedState: runstore.StagePreparing,
		TerminationSchemaVersion: contracts.APIVersion, Termination: termination,
		AbortID: "abort-retry-1", Deadline: time.Now().Add(time.Minute),
		Reason: runstore.Reason{Code: "stage_interrupted"},
	}); err != nil {
		t.Fatal(err)
	}
	advanced, err := runArtifacts.Write(
		ctx,
		contracts.ArtifactRef{Namespace: "inputs", Name: "source"},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("new source\n")},
		original.Ref.Revision,
	)
	if err != nil {
		t.Fatal(err)
	}
	targetID, targetStage := "stage-retry-2", workflow.EntryStage
	previous := sourceID
	progression := TerminationProgression{
		RunID: "run-1", StageExecutionID: sourceID,
		Progression: StageProgression{
			Decision: runstore.RecordStageTransitionDecisionParams{
				SourceExecutionID: sourceID, RunID: "run-1", Action: runstore.StageTransitionRetry,
				TargetStageName: &targetStage, TargetExecutionID: &targetID,
			},
			NextStage: &NextStageCreation{
				Params: runstore.CreateStageExecutionParams{
					LaneClass:        resolved.LaneClassModel,
					StageExecutionID: targetID, RunID: "run-1", StageName: targetStage,
					Attempt: 2, PreviousExecutionID: &previous,
					ExecutionConfigVariant: runstore.StageExecutionConfigBase,
					StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageJSON,
					StageContextSchemaVersion: contracts.APIVersion,
					StageContext: runstore.StageContextSnapshot{
						Parameters: map[string]string{"objective": "copy exactly"},
						Artifacts: map[string]runstore.PinnedContextArtifact{
							"source": {Required: true, Artifact: &advanced.Ref},
						},
					},
				},
				ContextPins: []ContextPin{{Name: "source", Ref: advanced.Ref}},
			},
		},
	}
	control, err = store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{
		OwnerID: "user-1", ExpectedRevision: control.Revision, Paused: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	err = persistence.CommitTerminationProgression(fixtureClaim(t, ctx, pool, "run-1"), progression)
	if !errors.Is(err, runstore.ErrQueuePaused) {
		t.Fatalf("retry admission while Queue paused = %v", err)
	}
	blocked, err := store.GetStageExecution(ctx, sourceID)
	if err != nil || blocked.State != runstore.StageAborting {
		t.Fatalf("paused retry changed source Stage = (%+v, %v)", blocked, err)
	}
	if decisions, listErr := store.ListStageTransitionDecisions(ctx, "run-1"); listErr != nil || len(decisions) != 0 {
		t.Fatalf("paused retry persisted decision = (%+v, %v)", decisions, listErr)
	}
	control, err = store.UpdateOwnerQueueControl(ctx, runstore.UpdateOwnerQueueControlParams{
		OwnerID: "user-1", ExpectedRevision: control.Revision, Paused: false,
	})
	if err != nil {
		t.Fatal(err)
	}
	err = persistence.CommitTerminationProgression(fixtureClaim(t, ctx, pool, "run-1"), progression)
	if err != nil {
		t.Fatal(err)
	}
	executions, err := store.ListStageExecutions(ctx, "run-1")
	if err != nil || len(executions) != 2 || executions[0].State != runstore.StageInterrupted ||
		executions[1].State != runstore.StagePreparing || executions[1].Attempt != 2 ||
		executions[1].PreviousExecutionID == nil || *executions[1].PreviousExecutionID != sourceID {
		t.Fatalf("retry executions = (%+v, %v)", executions, err)
	}
	first := executions[0].StageContext.Artifacts["source"].Artifact
	second := executions[1].StageContext.Artifacts["source"].Artifact
	if first == nil || second == nil || first.Revision == nil || second.Revision == nil ||
		*first.Revision == *second.Revision || *second.Revision != *advanced.Ref.Revision {
		t.Fatalf("retry context revisions = first:%+v second:%+v", first, second)
	}
	decisions, err := store.ListStageTransitionDecisions(ctx, "run-1")
	decision := slices.IndexFunc(decisions, func(decision runstore.StageTransitionDecision) bool {
		return decision.SourceExecutionID == sourceID
	})
	if err != nil || decision < 0 || decisions[decision].Action != runstore.StageTransitionRetry ||
		decisions[decision].TargetExecutionID == nil || *decisions[decision].TargetExecutionID != targetID {
		t.Fatalf("retry decisions = (%+v, %v)", decisions, err)
	}
	run, err := store.GetRun(ctx, "run-1")
	if err != nil || run.State != runstore.RunRunning {
		t.Fatalf("retry Run = (%+v, %v)", run, err)
	}
}

func TestPostgresEscalationProgressionIsAtomicAndOrdinalIsUnique(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedSchedulerPool(t, ctx)
	workflow := loadSchedulerWorkflow(t)
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	artifactService := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	runArtifacts := createSchedulerRun(t, ctx, store, artifactService, workflow)
	persistence, err := NewPostgresPersistence(pool, artifactpgtest.NewStorage(), runcost.ProjectParents)
	if err != nil {
		t.Fatal(err)
	}
	stageJSON, err := json.Marshal(workflow.Stages[workflow.EntryStage])
	if err != nil {
		t.Fatal(err)
	}
	input, err := runArtifacts.Read(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "source"})
	if err != nil {
		t.Fatal(err)
	}
	sourceID := "stage-escalation-1"
	_, err = persistence.CreateStageWithContext(fixtureClaim(t, ctx, pool, "run-1"), runstore.CreateStageExecutionParams{
		LaneClass:        resolved.LaneClassModel,
		StageExecutionID: sourceID, RunID: "run-1", StageName: workflow.EntryStage, Attempt: 1,
		ExecutionConfigVariant: runstore.StageExecutionConfigBase,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageJSON,
		StageContextSchemaVersion: contracts.APIVersion,
		StageContext: runstore.StageContextSnapshot{
			Parameters: map[string]string{"objective": "copy exactly"},
			Artifacts: map[string]runstore.PinnedContextArtifact{
				"source": {Required: true, Artifact: &input.Ref},
			},
		},
	}, []ContextPin{{Name: "source", Ref: input.Ref}})
	if err != nil {
		t.Fatal(err)
	}
	termination := runstore.StageTermination{
		Outcome: runstore.TerminationInterrupted,
		Code:    "permanent", Message: "non-retryable failure", Retryable: false,
		Phase: runstore.TerminationPreparing, OccurredAt: time.Now().UTC(),
	}
	if err := store.EnterAborting(ctx, runstore.EnterAbortingParams{
		StageExecutionID: sourceID, ExpectedState: runstore.StagePreparing,
		TerminationSchemaVersion: contracts.APIVersion, Termination: termination,
		AbortID: "abort-escalation-1", Deadline: time.Now().Add(time.Minute),
		Reason: runstore.Reason{Code: "stage_interrupted"},
	}); err != nil {
		t.Fatal(err)
	}

	targetID, targetStage, ordinal := "stage-escalation-2", workflow.EntryStage, 1
	previous := sourceID
	progression := TerminationProgression{
		RunID: "run-1", StageExecutionID: sourceID,
		Progression: StageProgression{
			Decision: runstore.RecordStageTransitionDecisionParams{
				SourceExecutionID: sourceID, RunID: "run-1", Action: runstore.StageTransitionEscalate,
				TargetStageName: &targetStage, TargetExecutionID: &targetID,
				EscalationOrdinal: &ordinal,
			},
			NextStage: &NextStageCreation{
				Params: runstore.CreateStageExecutionParams{
					LaneClass:        resolved.LaneClassModel,
					StageExecutionID: targetID, RunID: "run-1", StageName: targetStage,
					Attempt: 2, PreviousExecutionID: &previous,
					ExecutionConfigVariant: runstore.StageExecutionConfigInterruptedEscalation,
					EscalationOrdinal:      &ordinal,
					StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageJSON,
					StageContextSchemaVersion: contracts.APIVersion,
					StageContext: runstore.StageContextSnapshot{
						Parameters: map[string]string{"objective": "copy exactly"},
						Artifacts: map[string]runstore.PinnedContextArtifact{
							"source": {Required: true, Artifact: &input.Ref},
						},
					},
				},
				ContextPins: []ContextPin{{Name: "source", Ref: input.Ref}},
			},
		},
	}
	if err := persistence.CommitTerminationProgression(fixtureClaim(t, ctx, pool, "run-1"), progression); err != nil {
		t.Fatal(err)
	}
	if err := persistence.CommitTerminationProgression(fixtureClaim(t, ctx, pool, "run-1"), progression); !errors.Is(err, runstore.ErrConflict) {
		t.Fatalf("replayed escalation commit error = %v, want conflict", err)
	}
	executions, err := store.ListStageExecutions(ctx, "run-1")
	if err != nil || len(executions) != 2 || executions[0].State != runstore.StageInterrupted ||
		executions[1].State != runstore.StagePreparing ||
		executions[1].ExecutionConfigVariant != runstore.StageExecutionConfigInterruptedEscalation ||
		executions[1].EscalationOrdinal == nil || *executions[1].EscalationOrdinal != 1 ||
		executions[1].PreviousExecutionID == nil || *executions[1].PreviousExecutionID != sourceID {
		t.Fatalf("escalation executions = (%+v, %v)", executions, err)
	}
	decisions, err := store.ListStageTransitionDecisions(ctx, "run-1")
	if err != nil || len(decisions) != 1 || decisions[0].Action != runstore.StageTransitionEscalate ||
		decisions[0].EscalationOrdinal == nil || *decisions[0].EscalationOrdinal != 1 {
		t.Fatalf("escalation decisions = (%+v, %v)", decisions, err)
	}
	if _, err := pool.Exec(ctx, `
UPDATE stage_executions SET escalation_ordinal = 2
WHERE stage_execution_id = 'stage-escalation-2'`); persistencepostgres.SQLState(err) != persistencepostgres.SQLStateCheckViolation {
		t.Fatalf("escalation identity rewrite SQLSTATE = %q, error = %v", persistencepostgres.SQLState(err), err)
	}
	duplicateID, duplicatePrevious := "stage-escalation-duplicate", targetID
	_, err = store.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{
		LaneClass:        resolved.LaneClassModel,
		StageExecutionID: duplicateID, RunID: "run-1", StageName: targetStage,
		Attempt: 3, PreviousExecutionID: &duplicatePrevious,
		ExecutionConfigVariant: runstore.StageExecutionConfigInterruptedEscalation,
		EscalationOrdinal:      &ordinal,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageJSON,
		StageContextSchemaVersion: contracts.APIVersion,
		StageContext: runstore.StageContextSnapshot{
			Parameters: map[string]string{"objective": "copy exactly"},
			Artifacts: map[string]runstore.PinnedContextArtifact{
				"source": {Required: true, Artifact: &input.Ref},
			},
		},
	})
	if !errors.Is(err, runstore.ErrConflict) {
		t.Fatalf("duplicate escalation ordinal error = %v, want conflict", err)
	}
}

func terminalSuccessProgression(runID, sourceExecutionID string) StageProgression {
	return StageProgression{
		Decision: runstore.RecordStageTransitionDecisionParams{
			SourceExecutionID: sourceExecutionID,
			RunID:             runID,
			Action:            runstore.StageTransitionSucceed,
		},
		TerminalRunState: runstore.RunSucceeded,
		RunReason:        runstore.Reason{Code: "workflow_succeeded"},
	}
}

type finalizingFixture struct {
	store       *runstore.PostgresStore
	artifacts   *artifacts.Service
	persistence *PostgresPersistence
	workflow    resolved.ResolvedWorkflow
	executionID string
	result      stageresult.StageContentResult
}

func createFinalizingFixture(
	t *testing.T, ctx context.Context, pool *pgxpool.Pool,
) finalizingFixture {
	t.Helper()
	return createFinalizingFixtureWith(t, ctx, pool, nil)
}

// createFinalizingFixtureWith runs beforeResult after the Planner starts and
// before the Stage result enters finalization.
func createFinalizingFixtureWith(
	t *testing.T, ctx context.Context, pool *pgxpool.Pool, beforeResult func(),
) finalizingFixture {
	t.Helper()
	fixture := createRunningStageFixture(t, ctx, pool)
	if beforeResult != nil {
		beforeResult()
	}
	if err := fixture.persistence.EnterFinalizingWithResult(fixtureClaim(t, ctx, fixture.persistence.pool, "run-1"), runstore.EnterFinalizingParams{
		StageExecutionID: fixture.executionID, ResultSchemaVersion: contracts.APIVersion,
		Candidate: fixture.result, FinalizationID: "finalization-1", Deadline: time.Now().Add(time.Minute),
		Reason: runstore.Reason{Code: "planner_completed"},
	}); err != nil {
		t.Fatal(err)
	}
	return fixture
}

// createRunningStageFixture creates run-1 with one running Stage whose Planner
// started; result is the candidate its Planner would return.
func createRunningStageFixture(t *testing.T, ctx context.Context, pool *pgxpool.Pool) finalizingFixture {
	t.Helper()
	workflow := loadSchedulerWorkflow(t)
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	artifactService := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	runArtifacts := createSchedulerRun(t, ctx, store, artifactService, workflow)
	input, err := runArtifacts.Read(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "source"})
	if err != nil {
		t.Fatal(err)
	}
	written, err := runArtifacts.Write(
		ctx,
		contracts.ArtifactRef{Namespace: "builder", Name: "copied"},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("copied\n")},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	persistence, _ := NewPostgresPersistence(pool, artifactpgtest.NewStorage(), runcost.ProjectParents)
	stage := workflow.Stages["copy"]
	stageJSON, _ := json.Marshal(stage)
	executionID := "stage-finalizing"
	_, err = persistence.CreateStageWithContext(fixtureClaim(t, ctx, pool, "run-1"), runstore.CreateStageExecutionParams{
		LaneClass:        resolved.LaneClassModel,
		StageExecutionID: executionID, RunID: "run-1", StageName: "copy", Attempt: 1,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stageJSON,
		StageContextSchemaVersion: contracts.APIVersion,
		StageContext: runstore.StageContextSnapshot{
			Parameters: map[string]string{"objective": "copy exactly"},
			Artifacts: map[string]runstore.PinnedContextArtifact{
				"source": {Required: true, Artifact: &input.Ref},
			},
		},
	}, []ContextPin{{Name: "source", Ref: input.Ref}})
	if err != nil {
		t.Fatal(err)
	}
	startFixturePlanner(t, ctx, store, executionID)
	result := stageresult.StageContentResult{
		APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "copied",
		Artifacts: map[string]contracts.ArtifactRef{"copied": written.Ref},
	}
	return finalizingFixture{
		store: store, artifacts: artifactService, persistence: persistence,
		workflow: workflow, executionID: executionID, result: result,
	}
}

func createSchedulerRun(
	t *testing.T,
	ctx context.Context,
	store *runstore.PostgresStore,
	artifactService *artifacts.Service,
	workflow resolved.ResolvedWorkflow,
) artifacts.ScopedStore {
	return createSchedulerRunInProject(t, ctx, store, artifactService, workflow, nil)
}

func createSchedulerRunInProject(
	t *testing.T,
	ctx context.Context,
	store *runstore.PostgresStore,
	artifactService *artifacts.Service,
	workflow resolved.ResolvedWorkflow,
	projectID *string,
) artifacts.ScopedStore {
	t.Helper()
	return createSchedulerRunWithParameters(t, ctx, store, artifactService, workflow, projectID, map[string]string{"objective": "copy exactly"})
}

func createSchedulerRunWithParameters(
	t *testing.T,
	ctx context.Context,
	store *runstore.PostgresStore,
	artifactService *artifacts.Service,
	workflow resolved.ResolvedWorkflow,
	projectID *string, parameters map[string]string,
) artifacts.ScopedStore {
	t.Helper()
	workflowJSON, _ := json.Marshal(workflow)
	var limit *int64
	var reserve int64
	if b := workflow.TokenBudget; b != nil {
		limit = &b.MaxTotalTokens
		reserve = b.VerificationReserve
	}
	if _, err := runstoretest.CreateRun(ctx, store, runstore.CreateRunParams{
		LaneClass: resolved.EntryLaneClass(workflow), MaxTotalTokens: limit, VerificationReserve: reserve,
		RunID: "run-1", OwnerID: "user-1", WorkflowName: workflow.Ref.Name,
		ProjectID:       projectID,
		WorkflowVersion: workflow.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion,
		WorkflowSnapshot: workflowJSON, Parameters: parameters,
		RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot(),
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.TransitionRun(
		ctx, "run-1", runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"},
	); err != nil {
		t.Fatal(err)
	}
	if _, err := store.TransitionRun(
		ctx, "run-1", runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"},
	); err != nil {
		t.Fatal(err)
	}
	// Only the trusted Run-creation fork creates inputs/<slot> (ART-R16,
	// ART-R76): from the owner's UserScope, or from the Project of a Project
	// Run.
	var source artifacts.ScopedStore
	var err error
	if projectID == nil {
		source, err = artifactService.User("user-1")
	} else {
		source, err = artifactService.Project(*projectID)
	}
	if err != nil {
		t.Fatal(err)
	}
	written, err := source.Write(
		ctx,
		contracts.ArtifactRef{Namespace: "sources", Name: "source"},
		artifacts.Payload{MediaType: "text/plain", Data: []byte("source\n")},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	// Fork the input as Run creation does.
	sourceScope, err := artifacts.UserScope("user-1")
	if projectID != nil {
		sourceScope, err = artifacts.ProjectScope(*projectID)
	}
	if err != nil {
		t.Fatal(err)
	}
	run, err := artifacts.RunScope("run-1")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := artifactService.Fork(ctx, artifacts.Fork{
		Kind: artifacts.LineageInputFork, Source: sourceScope, SourceRef: written.Ref,
		Target: run, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: "source"},
	}); err != nil {
		t.Fatal(err)
	}
	runArtifacts, err := artifactService.Run("run-1")
	if err != nil {
		t.Fatal(err)
	}
	return runArtifacts
}

func createBoundProjectRunOutput(
	t *testing.T,
	ctx context.Context,
	pool *pgxpool.Pool,
	artifactService *artifacts.Service,
	runID string,
	projectID string,
	outputName string,
	payload string,
) contracts.ArtifactRef {
	t.Helper()
	workflow := loadSchedulerWorkflow(t)
	workflowJSON, err := json.Marshal(workflow)
	if err != nil {
		t.Fatal(err)
	}
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	if _, err := runstoretest.CreateRun(ctx, store, runstore.CreateRunParams{
		LaneClass: resolved.LaneClassModel,
		RunID:     runID, OwnerID: "user-1", ProjectID: &projectID,
		WorkflowName: workflow.Ref.Name, WorkflowVersion: workflow.Ref.Version,
		WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: workflowJSON,
		Parameters:    map[string]string{"objective": "copy exactly"},
		RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot(),
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.TransitionRun(
		ctx, runID, runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"},
	); err != nil {
		t.Fatal(err)
	}
	if _, err := store.TransitionRun(
		ctx, runID, runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"},
	); err != nil {
		t.Fatal(err)
	}
	runArtifacts, err := artifactService.Run(runID)
	if err != nil {
		t.Fatal(err)
	}
	written, err := runArtifacts.Write(
		ctx, contracts.ArtifactRef{Namespace: "builder", Name: outputName},
		artifacts.Payload{MediaType: "text/plain", Data: []byte(payload)}, nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	bound, err := bindOutput(ctx, artifactService, runID, outputName, written.Ref)
	if err != nil {
		t.Fatal(err)
	}
	return bound.TargetRef
}

func loadSchedulerWorkflow(t *testing.T) resolved.ResolvedWorkflow {
	t.Helper()
	snapshot, _, err := configload.LoadUnionReadOnly("../../testdata/configs", filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := snapshot.Workflow("artifact-copy@1")
	if err != nil {
		t.Fatal(err)
	}
	return workflow
}

type postgresTestWorkerInvoker struct {
	pause     *contracts.ArtifactRef
	deadlines []time.Time
	result    stageresult.StageContentResult
	calls     int
	// before, when set, acts as the Worker before it answers; its error fails
	// the Worker invocation.
	before func(context.Context, contracts.WorkerHandle) error
}

func (i *postgresTestWorkerInvoker) Invoke(
	ctx context.Context,
	_ string,
	handle contracts.WorkerHandle,
	request contracts.StageContentRequest,
) (contracts.WorkerCompletion, error) {
	i.calls++
	i.deadlines = append(i.deadlines, request.Deadline)
	if i.before != nil {
		if err := i.before(ctx, handle); err != nil {
			return contracts.WorkerCompletion{}, err
		}
	}
	result := i.result.Clone()
	return contracts.WorkerCompletion{
		APIVersion: contracts.APIVersion,
		Result: &contracts.WorkerResult{
			SubtaskID: request.SubtaskID, Result: result.Summary,
			Observations: contracts.WorkerObservations{
				Profile: contracts.WorkerObservationProfileLeanV1,
				Tools:   map[string]contracts.ToolObservationCount{},
			},
			Artifacts: result.Artifacts, Summarized: result.Summarized,
		},
		Pause: i.pause, InvocationID: "worker-postgres-test", StateRevision: 2,
	}, nil
}

func testSchedulerRuntimeTransport() RuntimeTransportSettings {
	return RuntimeTransportSettings{
		ArtifactAPIURL:        "https://control.test",
		RequestTimeoutSeconds: 5,
	}
}

func isolatedSchedulerPool(t *testing.T, ctx context.Context) *pgxpool.Pool {
	t.Helper()
	return isolatedSchedulerPoolWithOptions(t, ctx, postgrestest.Options{})
}

func isolatedSchedulerPoolWithOptions(t *testing.T, ctx context.Context, options postgrestest.Options) *pgxpool.Pool {
	t.Helper()
	pool := postgrestest.NewPool(t, ctx, "", options)
	if _, err := persistencepostgres.ApplyMigrations(ctx, pool, persistencepostgres.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	return pool
}

func startFixturePlanner(t *testing.T, ctx context.Context, store *runstore.PostgresStore, executionID string) {
	t.Helper()
	startedData, err := json.Marshal(map[string]string{
		"stageExecutionId": executionID,
		"sessionId":        "session-finalizing",
		"invocationId":     "invocation-finalizing",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := store.StartPlanner(ctx, runstore.StartPlannerParams{
		StageExecutionID: executionID, SessionID: "session-finalizing", InvocationID: "invocation-finalizing",
		StateSchemaVersion: contracts.APIVersion, InitialState: json.RawMessage(`{"status":"test"}`),
		RunEvent: runstore.RunEventAppend{
			EventID: "planner-started-finalizing", EventSchemaVersion: contracts.APIVersion,
			Kind: runstore.RunEventPlannerStarted, Data: startedData,
		},
		Reason: runstore.Reason{Code: "planner_started"},
	}); err != nil {
		t.Fatal(err)
	}

}
