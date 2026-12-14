package config

import (
	"context"
	"encoding/json"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditservice"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestDeploymentModelSelectionAuditDraftStartsWithCapturedProfile(t *testing.T) {
	testCapturedProfile(t, false)
}
func TestProjectModelAuditDraftRetainsChoice(t *testing.T) {
	testCapturedProfile(t, true)
}
func testCapturedProfile(t *testing.T, explicit bool) {
	pool := modelAuditPool(t)
	root, _ := modelSelectionFixture(t)
	modelAuditProfileFixture(t, root)
	manager := configuredModelManager(t, root, settingsstore.NewPostgresStore(pool))
	credentialLookup := developmentCredentialLookup(t, manager.Snapshot())
	service, err := auditservice.New(auditservice.Options{Storage: artifactpgtest.NewStorage(),
		Pool: pool, Profiles: manager,
		TransactionLLMCredentials: runtimeconfigtest.TransactionLLMCredentialLookupFactoryFunc(
			func(pgx.Tx) (resolved.CredentialLookup, error) { return credentialLookup, nil },
		),
		CredentialGuard: modelAuditGuard{},
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx := t.Context()
	project, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{
		ProjectID: "project-model-audit", OwnerID: "owner-model-audit", Kind: projectstore.KindProject,
		Name: "Captured model", IdempotencyKey: "project-model-audit", RequestDigest: contentdigest.Bytes([]byte("project")),
	})
	if err != nil {
		t.Fatal(err)
	}
	store, err := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool)).Project(project.ProjectID)
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]contracts.ArtifactRef{}
	for name, payload := range map[string]artifacts.Payload{
		"source":    {MediaType: "text/plain", Data: []byte("fixture source")},
		"checklist": {MediaType: "application/json", Data: []byte(`{"schema":"contractor.audit.checklist.v1","items":[{"key":"check-auth","version":"1","statement":"Verify authentication.","applicability":"always","allowed_methods":["static"],"required_evidence":[],"review_policy":"automatic"}]}`)},
	} {
		written, err := store.Write(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: name}, payload, nil)
		if err != nil {
			t.Fatal(err)
		}
		inputs[name] = written.Ref
	}
	if explicit {
		model := "fixture-a"
		project, err = projectstore.NewPostgresStore(pool).Update(ctx, projectstore.UpdateParams{ProjectID: project.ProjectID, OwnerID: project.OwnerID, Name: project.Name, ExpectedRevision: project.Revision, SetModel: true, ModelID: &model})
		if err != nil {
			t.Fatal(err)
		}
	}
	draft, created, err := service.CreateDraft(ctx, auditservice.CreateDraftParams{
		AuditID: "audit-model-one", OwnerID: project.OwnerID, ProjectID: project.ProjectID,
		Profile: auditservice.ProfileSelector{Name: "model-checklist", Version: "1"},
		Inputs:  inputs, RuntimeLabels: []string{}, IdempotencyKey: "draft-model-one",
		RequestDigest: contentdigest.Bytes([]byte("draft-model-one")),
	})
	if err != nil || !created {
		t.Fatalf("create draft: created=%t err=%v", created, err)
	}
	// Read through PostgreSQL JSONB before start, just like the reported check.
	stored, err := service.Get(ctx, project.OwnerID, draft.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	info, err := manager.GetModelSelection(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manager.ReplaceModelSelection(ctx, settingsstore.ModelSelectionValue{
		DefaultModel: "fixture-b", Roles: map[string]string{},
	}, 1, info.CatalogDigest); err != nil {
		t.Fatal(err)
	}
	if explicit {
		model := "fixture-b"
		if _, err := projectstore.NewPostgresStore(pool).Update(ctx, projectstore.UpdateParams{ProjectID: project.ProjectID, OwnerID: project.OwnerID, Name: project.Name, ExpectedRevision: project.Revision, SetModel: true, ModelID: &model}); err != nil {
			t.Fatal(err)
		}
	}
	params := auditservice.StartParams{
		OwnerID: project.OwnerID, AuditID: draft.AuditID, ExpectedRevision: draft.Revision,
		IdempotencyKey: "start-model-one", RequestDigest: contentdigest.Bytes([]byte("start-model-one")),
	}
	started, err := service.Start(ctx, params)
	if err != nil || started.Audit.State != auditstore.AuditActive {
		t.Fatalf("start retained draft: state=%s tasks=%d err=%v", started.Audit.State, started.Audit.TaskCount, err)
	}
	profile, err := auditprofile.DecodePinnedProgram(started.Audit.ProfileSnapshot)
	if err != nil || profile.Ref.Digest != stored.Profile.Digest ||
		profile.Workflows["check"].Stages["copy"].ModelDefaults["worker"].ContextWindowTokens != 131072 {
		t.Fatalf("start lost captured model or digest: %v", err)
	}
	selection := profile.Workflows["check"].Stages["copy"].ExecutionConfig.Agents["builder"]
	if profile.Workflows["check"].Stages["copy"].ProjectModelDefaults != explicit {
		t.Fatal("origin changed")
	}
	if selection.SummarizerModelPolicy == nil || selection.SummarizerModelPolicy.ModelSource == nil || selection.SummarizerModelPolicy.InferencePolicy().Ref != selection.ModelPolicy.Ref {
		t.Fatal("stored Audit lost parent-model inheritance")
	}
	if !reflect.DeepEqual(started.Audit.ProfileSnapshot, stored.ProfileSnapshot) {
		t.Fatal("start rewrote the retained profile")
	}
	replayed, err := service.Start(ctx, params)
	if err != nil || !replayed.Replayed || replayed.Audit.Revision != started.Audit.Revision {
		t.Fatalf("start replay: replayed=%t err=%v", replayed.Replayed, err)
	}
	// Eval dispatch creates a new draft from the retained effective profile.
	// It must not substitute the now-selected fixture-b model.
	expected, err := contentdigest.JSON(profile)
	if err != nil {
		t.Fatal(err)
	}
	evalDraft, created, err := service.CreateDraft(ctx, auditservice.CreateDraftParams{
		AuditID: "audit-model-eval", OwnerID: project.OwnerID, ProjectID: project.ProjectID,
		Profile:       auditservice.ProfileSelector{Name: "model-checklist", Version: "1"},
		PinnedProfile: &profile, ExpectedProfileSHA256: expected,
		Inputs: inputs, RuntimeLabels: []string{}, IdempotencyKey: "draft-model-eval",
		RequestDigest: contentdigest.Bytes([]byte("draft-model-eval")),
	})
	if err != nil || !created || evalDraft.Profile.Digest != draft.Profile.Digest {
		t.Fatalf("reuse prepared Eval profile: created=%t err=%v", created, err)
	}
	if _, err := service.Start(ctx, auditservice.StartParams{
		OwnerID: project.OwnerID, AuditID: evalDraft.AuditID, ExpectedRevision: evalDraft.Revision,
		IdempotencyKey: "start-model-eval", RequestDigest: contentdigest.Bytes([]byte("start-model-eval")),
	}); err != nil {
		t.Fatalf("start reused Eval profile: %v", err)
	}
}

type modelAuditGuard struct{}

func (modelAuditGuard) WithRunCreation(_ context.Context, fn func() error) error { return fn() }

func modelAuditPool(t *testing.T) *pgxpool.Pool {
	t.Helper()
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
	if _, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	return pool
}

func TestModelCapacityBootstrapRestart(t *testing.T) {
	root, models := modelSelectionFixture(t)
	modelAuditProfileFixture(t, root)
	ctx := t.Context()
	open := func(store *settingsstore.PostgresStore) *Manager {
		m, err := NewManager(ManagerOptions{OperatorRoot: root, ManagedRoot: filepath.Join(t.TempDir(), "managed")})
		if err != nil {
			t.Fatal(err)
		}
		if err := m.ConfigureModelSelection(ctx, store); err != nil {
			t.Fatal(err)
		}
		return m
	}
	store := settingsstore.NewPostgresStore(modelAuditPool(t))
	m := open(store)
	before, err := m.GetModelSelection(ctx)
	if err != nil {
		t.Fatal(err)
	}
	lookup := developmentCredentialLookup(t, m.Snapshot())
	run, err := m.ResolveRunWorkflow(ctx, "artifact-modeled@1", lookup)
	if err != nil {
		t.Fatal(err)
	}
	audit, err := m.ResolveAuditProfile(ctx, "model-checklist@1")
	if err != nil {
		t.Fatal(err)
	}
	seed := settingsstore.ModelSelectionValue{DefaultModel: "fixture-b", Roles: map[string]string{}}
	data, err := json.Marshal(fixtureModelCatalog(models, seed))
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(root, "model-selection.json"), data)
	restarted := open(store)
	after, err := restarted.GetModelSelection(ctx)
	if err != nil || !reflect.DeepEqual(before, after) {
		t.Fatalf("bootstrap replaced stored selection: %v", err)
	}
	fresh := open(settingsstore.NewPostgresStore(modelAuditPool(t)))
	info, err := fresh.GetModelSelection(ctx)
	if err != nil || info.Selection.DefaultModel != "fixture-b" || info.CatalogDigest != before.CatalogDigest {
		t.Fatalf("fresh selection or digest: %v", err)
	}
	if _, err := fresh.ResolvePinnedRunWorkflow(ctx, run, lookup); err != nil {
		t.Fatal(err)
	}
	if _, err := fresh.ResolvePinnedAuditProfile(ctx, audit); err != nil {
		t.Fatal(err)
	}
}
