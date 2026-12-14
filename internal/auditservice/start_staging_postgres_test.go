package auditservice

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	managedcredentials "github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Starting an Audit commits the exact baseline atomically. No separate
// worklist or package is staged by a failed start (AUD-R225).
func TestAuditStartRetriesAtomicActivationWithoutStagedPackages(t *testing.T) {
	ctx := t.Context()
	pool := isolatedAuditServicePool(t, ctx, os.Getenv("CONTRACTOR_TEST_DATABASE_URL"))
	guard := &failingCredentialGuard{failures: 1}
	service := newStartStagingService(t, pool, guard)
	project, draft := createStartStagingDraft(t, ctx, pool, service, "retry", 3)
	params := StartParams{OwnerID: project.OwnerID, AuditID: draft.AuditID, ExpectedRevision: draft.Revision, IdempotencyKey: "retry-start", RequestDigest: serviceTestDigest("retry-start")}
	if _, err := service.Start(ctx, params); postgres.SQLState(err) != postgres.SQLStateSerializationFailure {
		t.Fatalf("failed activation=%v", err)
	}
	current, err := service.Get(ctx, project.OwnerID, draft.AuditID)
	if err != nil || current.State != auditstore.AuditDraft || current.Revision != draft.Revision || current.BaselineSnapshot != nil {
		t.Fatalf("partially activated draft=%+v error=%v", current, err)
	}
	if staged := auditBindingRevisions(t, ctx, pool, project.ProjectID, draft.AuditID); len(staged) != 0 {
		t.Fatalf("invented staged packages: %v", staged)
	}
	started, err := service.Start(ctx, params)
	if err != nil || started.Replayed || started.Audit.State != auditstore.AuditActive {
		t.Fatalf("retried activation=%+v error=%v", started, err)
	}
}

// An activation waiting on a purged draft cannot leave a binding in either scope.
func TestAuditStartStagingWaitsForPurge(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedAuditServicePool(t, ctx, databaseURL)
	service := newStartStagingService(t, pool, &failingCredentialGuard{})
	project, draft := createStartStagingDraft(t, ctx, pool, service, "purge", 2)

	purge, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer purge.Rollback(context.Background())
	if _, err := purge.Exec(ctx, `SELECT 1 FROM audits WHERE audit_id = $1 FOR UPDATE`, draft.AuditID); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		_, err := service.Start(ctx, StartParams{
			OwnerID: project.OwnerID, AuditID: draft.AuditID, ExpectedRevision: draft.Revision,
			IdempotencyKey: "start-staging-purge", RequestDigest: serviceTestDigest("start-staging-purge"),
		})
		done <- err
	}()
	waitForStartStagingLock(t, ctx, pool, int(purge.Conn().PgConn().PID()))
	if _, err := purge.Exec(ctx, `DELETE FROM audits WHERE audit_id = $1`, draft.AuditID); err != nil {
		t.Fatal(err)
	}
	if err := purge.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	if err := <-done; !errors.Is(err, auditstore.ErrNotFound) {
		t.Fatalf("start of a purged draft = %v", err)
	}
	if staged := auditBindingRevisions(t, ctx, pool, project.ProjectID, draft.AuditID); len(staged) != 0 {
		t.Fatalf("start staged %v for a purged Audit", staged)
	}
}

func newStartStagingService(t *testing.T, pool *pgxpool.Pool, guard CredentialReferenceGuard) *Service {
	t.Helper()
	profiles := loadAuditServiceProfiles(t)
	gateway, err := profiles.LLMGateway("test-gateway@1")
	if err != nil {
		t.Fatal(err)
	}
	development, err := managedcredentials.NewStaticProvider([]managedcredentials.StaticEntry{{
		Metadata: resolved.CredentialMetadata{
			Ref:        llmgateway.LLMCredentialRef{CredentialID: "development-worker"},
			LLMGateway: gateway.Ref, Unrestricted: true,
		},
		Token: contracts.NewSecretString("development-test-token"),
	}})
	if err != nil {
		t.Fatal(err)
	}
	transactionCredentials, err := managedcredentials.NewTransactionLookupFactory(development)
	if err != nil {
		t.Fatal(err)
	}
	service, err := New(Options{Storage: artifactpgtest.NewStorage(),
		Pool: pool, Profiles: profiles, TransactionLLMCredentials: transactionCredentials,
		CredentialGuard: guard,
	})
	if err != nil {
		t.Fatal(err)
	}
	return service
}

// createStartStagingDraft creates a checklist draft with items automatic
// checks.
func createStartStagingDraft(
	t *testing.T, ctx context.Context, pool *pgxpool.Pool, service *Service, name string, items int,
) (projectstore.Project, auditstore.Audit) {
	return createStartStagingDraftWithSelection(t, ctx, pool, service, name, items, "")
}

func createStartStagingDraftWithSelection(
	t *testing.T, ctx context.Context, pool *pgxpool.Pool, service *Service, name string, items int,
	expectedProfileSHA256 string,
) (projectstore.Project, auditstore.Audit) {
	t.Helper()
	project, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{
		ProjectID: "project-staging-" + name, OwnerID: "owner-staging-" + name,
		Kind: projectstore.KindProject, Name: "Start staging " + name,
		IdempotencyKey: "project-staging-" + name, RequestDigest: serviceTestDigest("project-staging-" + name),
	})
	if err != nil {
		t.Fatal(err)
	}
	projectArtifacts, err := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool)).Project(project.ProjectID)
	if err != nil {
		t.Fatal(err)
	}
	entries := make([]string, items)
	for index := range entries {
		entries[index] = fmt.Sprintf(`{"key":"check-%d","version":"1","statement":"Verify %d.","applicability":"always","allowed_methods":["static"],"required_evidence":[],"review_policy":"automatic"}`, index, index)
	}
	checklist, err := projectArtifacts.Write(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "checklist-" + name},
		artifacts.Payload{MediaType: "application/json", Data: []byte(
			`{"schema":"contractor.audit.checklist.v1","items":[` + strings.Join(entries, ",") + `]}`,
		)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	draft, _, err := service.CreateDraft(ctx, CreateDraftParams{
		AuditID: "audit-staging-" + name, OwnerID: project.OwnerID, ProjectID: project.ProjectID,
		ExpectedProfileSHA256: expectedProfileSHA256,
		Profile:               ProfileSelector{Name: "test-checklist", Version: "1"},
		Inputs:                map[string]contracts.ArtifactRef{"checklist": checklist.Ref},
		Scope:                 Scope{Objective: "Exercise Audit start staging"},
		IdempotencyKey:        "create-staging-" + name, RequestDigest: serviceTestDigest("create-staging-" + name),
	})
	if err != nil {
		t.Fatal(err)
	}
	return project, draft
}

// auditBindingRevisions lists every Audit-managed revision of projectID as
// name@revision.
func auditBindingRevisions(t *testing.T, ctx context.Context, pool *pgxpool.Pool, projectID, auditID string) []string {
	t.Helper()
	rows, err := pool.Query(ctx, `
SELECT name || '@' || revision
  FROM artifact_binding_revisions
 WHERE (scope_kind = 'project' AND scope_id = $1 AND starts_with(namespace, 'audit-')) OR (scope_kind='audit' AND scope_id=$2)
 ORDER BY name, revision`, projectID, auditID)
	if err != nil {
		t.Fatal(err)
	}
	result := []string{}
	for rows.Next() {
		var revision string
		if err := rows.Scan(&revision); err != nil {
			t.Fatal(err)
		}
		result = append(result, revision)
	}
	if err := rows.Err(); err != nil {
		t.Fatal(err)
	}
	return result
}

// waitForStartStagingLock waits until a start's staging transaction waits on
// the draft row lock.
func waitForStartStagingLock(t *testing.T, ctx context.Context, pool *pgxpool.Pool, blockerPID int) {
	t.Helper()
	deadline := time.NewTimer(5 * time.Second)
	defer deadline.Stop()
	for {
		var waiting int
		if err := pool.QueryRow(ctx, `
SELECT count(*)
  FROM pg_stat_activity
 WHERE datname = current_database() AND wait_event_type = 'Lock'
   AND $1 = ANY(pg_blocking_pids(pid))`, blockerPID).Scan(&waiting); err != nil {
			t.Fatal(err)
		}
		if waiting == 1 {
			return
		}
		select {
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-deadline.C:
			t.Fatal("start staging did not wait for the Audit row lock")
		case <-time.After(10 * time.Millisecond):
		}
	}
}

// failingCredentialGuard fails its first failures critical sections with a
// definite serialization failure before running them.
type failingCredentialGuard struct {
	mu       sync.Mutex
	failures int
}

func (g *failingCredentialGuard) WithRunCreation(ctx context.Context, fn func() error) error {
	g.mu.Lock()
	fail := g.failures > 0
	if fail {
		g.failures--
	}
	g.mu.Unlock()
	if fail {
		return &pgconn.PgError{Code: postgres.SQLStateSerializationFailure, Message: "test transaction conflict"}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return fn()
}

// deploymentBoundCatalog models the Manager boundary using an already valid
// fixture policy, retaining the same model while freezing its default binding.
type deploymentBoundCatalog struct{ ProfileCatalog }

func (c deploymentBoundCatalog) ResolveProjectAuditProfile(ctx context.Context, selector string, id *string) (auditprofile.PinnedProgram, settingsstore.ModelSelectionPin, error) {
	profile, pin, err := c.ProfileCatalog.ResolveProjectAuditProfile(ctx, selector, id)
	if err != nil {
		return profile, pin, err
	}
	for role, binding := range profile.Workflows {
		for name, stage := range binding.Stages {
			for _, consumer := range stage.ExecutionConfig.Agents {
				stage.ModelDefaults = map[string]contracts.ResolvedModelPolicy{"worker": consumer.ModelPolicy.Clone()}
				break
			}
			binding.Stages[name] = stage
		}
		profile.Workflows[role] = binding
	}
	profile.Ref.Digest, err = profile.Digest()
	return profile, pin, err
}

func TestAuditDraftCatalogSelectionPrecedesDeploymentBinding(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx := t.Context()
	pool := isolatedAuditServicePool(t, ctx, databaseURL)
	service := newStartStagingService(t, pool, &failingCredentialGuard{})
	catalog, err := service.profiles.AuditProfile("test-checklist@1")
	if err != nil {
		t.Fatal(err)
	}
	selected, err := contentdigest.JSON(catalog)
	if err != nil {
		t.Fatal(err)
	}
	service.profiles = deploymentBoundCatalog{ProfileCatalog: service.profiles}
	project, draft := createStartStagingDraftWithSelection(t, ctx, pool, service, "bound-selection", 1, selected)
	restored, err := auditprofile.DecodePinnedProgram(draft.ProfileSnapshot)
	if err != nil || restored.Ref.Name != catalog.Ref.Name || restored.Ref.Version != catalog.Ref.Version || restored.Ref.Digest == catalog.Ref.Digest {
		t.Fatalf("stored bound selection=%+v: %v", restored.Ref, err)
	}
	started, err := service.Start(ctx, StartParams{OwnerID: project.OwnerID, AuditID: draft.AuditID, ExpectedRevision: draft.Revision, IdempotencyKey: "start-bound-selection", RequestDigest: serviceTestDigest("start-bound-selection")})
	if err != nil || started.Audit.State != auditstore.AuditActive {
		t.Fatalf("bound Audit start=%s: %v", started.Audit.State, err)
	}
}

type changingProjectCatalog struct {
	ProfileCatalog
	change func() error
}

func (c changingProjectCatalog) ResolveProjectAuditProfile(ctx context.Context, raw string, id *string) (auditprofile.PinnedProgram, settingsstore.ModelSelectionPin, error) {
	p, pin, err := c.ProfileCatalog.ResolveProjectAuditProfile(ctx, raw, id)
	if err == nil {
		err = c.change()
	}
	return p, pin, err
}

func TestProjectModelDraftRevisionRace(t *testing.T) {
	ctx := t.Context()
	pool := isolatedAuditServicePool(t, ctx, os.Getenv("CONTRACTOR_TEST_DATABASE_URL"))
	service := newStartStagingService(t, pool, &failingCredentialGuard{})
	project, draft := createStartStagingDraft(t, ctx, pool, service, "model-race", 1)
	var selection DraftSelection
	if err := json.Unmarshal(draft.InputSelection, &selection); err != nil {
		t.Fatal(err)
	}
	service.profiles = changingProjectCatalog{service.profiles, func() error {
		id := "fixture-a"
		_, err := projectstore.NewPostgresStore(pool).Update(ctx, projectstore.UpdateParams{ProjectID: project.ProjectID, OwnerID: project.OwnerID, ExpectedRevision: 1, Name: project.Name, ModelID: &id, SetModel: true})
		return err
	}}
	_, created, err := service.CreateDraft(ctx, CreateDraftParams{AuditID: "audit-stale", OwnerID: project.OwnerID, ProjectID: project.ProjectID, Profile: ProfileSelector{Name: "test-checklist", Version: "1"}, Inputs: map[string]contracts.ArtifactRef{"checklist": selection.Inputs["checklist"].Ref}, Scope: Scope{Objective: "Test revision ordering"}, IdempotencyKey: "stale", RequestDigest: serviceTestDigest("stale")})
	if created || !errors.Is(err, projectstore.ErrPrecondition) {
		t.Fatalf("stale Audit: %v %v", created, err)
	}
}

func TestProjectModelPreview(t *testing.T) {
	ctx := t.Context()
	pool := isolatedAuditServicePool(t, ctx, os.Getenv("CONTRACTOR_TEST_DATABASE_URL"))
	service := newStartStagingService(t, pool, &failingCredentialGuard{})
	project, draft := createStartStagingDraft(t, ctx, pool, service, "model-review", 1)
	var selection DraftSelection
	if err := json.Unmarshal(draft.InputSelection, &selection); err != nil {
		t.Fatal(err)
	}
	profile, pin, err := service.profiles.ResolveProjectAuditProfile(ctx, "test-checklist@1", nil)
	if err != nil {
		t.Fatal(err)
	}
	pin.ProjectRevision = project.Revision
	digest, err := pin.ReviewDigest(project.ProjectID, "auditProfile", "test-checklist@1", profile.Ref.Digest)
	if err != nil {
		t.Fatal(err)
	}
	params := CreateDraftParams{AuditID: "audit-preview", OwnerID: project.OwnerID, ProjectID: project.ProjectID, Profile: ProfileSelector{Name: "test-checklist", Version: "1"}, Inputs: map[string]contracts.ArtifactRef{"checklist": selection.Inputs["checklist"].Ref}, Scope: Scope{Objective: "Test revision ordering"}, IdempotencyKey: "stale", RequestDigest: serviceTestDigest("stale")}
	submit := func(review string) (auditstore.Audit, bool, error) {
		params.ExpectedModelSelectionDigest = review
		params.RequestDigest, err = CreateDraftRequestDigest(params)
		if err != nil {
			t.Fatal(err)
		}
		return service.CreateDraft(ctx, params)
	}
	if _, ok, err := submit(serviceTestDigest("changed")); ok || !errors.Is(err, settingsstore.ErrPrecondition) {
		t.Fatal(err)
	}
	if _, ok, err := submit(digest); !ok || err != nil {
		t.Fatal(err)
	}
	service.profiles = changingProjectCatalog{service.profiles, func() error { t.Fatal("replay read mutable defaults"); return nil }}
	if a, ok, err := submit(digest); ok || err != nil || a.AuditID != params.AuditID {
		t.Fatalf("replay: %v", err)
	}
	if _, ok, err := submit(serviceTestDigest("changed")); ok || !errors.Is(err, contracts.ErrIdempotencyConflict) {
		t.Fatalf("changed: %v", err)
	}
}
