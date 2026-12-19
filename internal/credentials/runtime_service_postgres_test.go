package credentials

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"

	"github.com/grauwolf32/contractor/internal/agentprincipal"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/persistence/leasetest"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5/pgconn"
)

func TestRuntimeCredentialPostgresLifecycleReplayAndSecretBoundary(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedCredentialPool(t, ctx, databaseURL)
	barrier := NewLifecycleBarrier()
	repository := NewRuntimeCredentialRepository(pool)
	cipher, err := NewTokenCipher(bytes.Repeat([]byte{0x71}, 32))
	if err != nil {
		t.Fatal(err)
	}
	service, err := NewRuntimeCredentialService(RuntimeCredentialServiceOptions{
		Pool: pool, Lease: leasetest.Hold(t, pool).Lease, Cipher: cipher, Usage: repository,
		Projects: projectstore.NewPostgresStore(pool), Audits: staticAuditDispatchHolds{}, Barrier: barrier,
		Now: func() time.Time { return time.Date(2026, 8, 31, 18, 0, 0, 0, time.UTC) },
	})
	if err != nil {
		t.Fatal(err)
	}

	otlpSecret := "Bearer otlp-secret-never-persist"
	otlp, _ := NewOTLPHeadersCredential(map[string]string{"Authorization": otlpSecret, "X-Tenant": "tenant-a"})
	basic, _ := NewHTTPProxyBasicCredential("proxy-user", "basic-secret-never-persist")
	bearer, _ := NewHTTPProxyBearerCredential("bearer-secret-never-persist")
	interactsh, _ := NewInteractshTokenCredential("interactsh-secret-never-persist")
	caido, _ := NewCaidoBearerCredential("caido-secret-never-persist")
	tests := []struct {
		id       string
		key      string
		material RuntimeCredentialMaterial
	}{
		{id: "otel-auth", key: "runtime-create-otel", material: otlp},
		{id: "proxy-basic", key: "runtime-create-basic", material: basic},
		{id: "proxy-bearer", key: "runtime-create-bearer", material: bearer},
		{id: "caido-bearer", key: "runtime-create-caido", material: caido},
		{id: "interactsh-token", key: "runtime-create-interactsh", material: interactsh},
	}
	for _, test := range tests {
		request := RuntimeCredentialCreateRequest{
			CredentialID: test.id, Material: test.material,
			IdempotencyKey: test.key, ActorID: "operator",
		}
		created, err := service.Create(ctx, request)
		if err != nil || created.Replayed || created.Credential.CredentialID != test.id || created.Credential.Kind != test.material.kind {
			t.Fatalf("create %s = (%+v, %v)", test.id, created, err)
		}
		encoded, err := json.Marshal(created.Credential)
		if err != nil || bytes.Contains(encoded, []byte("secret")) || bytes.Contains(encoded, []byte("cipher")) {
			t.Fatalf("unsafe metadata for %s = (%s, %v)", test.id, encoded, err)
		}
		replayed, err := service.Create(ctx, request)
		if err != nil || !replayed.Replayed ||
			replayed.Credential.CredentialID != created.Credential.CredentialID ||
			replayed.Credential.Kind != created.Credential.Kind ||
			replayed.Credential.CreatedBy != created.Credential.CreatedBy ||
			!replayed.Credential.CreatedAt.Equal(created.Credential.CreatedAt) {
			t.Fatalf("replay %s = (%+v, %v)", test.id, replayed, err)
		}
		want := append([]byte(nil), test.material.canonical...)
		if err := service.Use(ctx, test.id, []string{string(test.material.kind)}, func(material *RuntimeCredentialMaterial) error {
			return material.WithPlaintext(func(kind RuntimeCredentialKind, plaintext []byte) error {
				if kind != test.material.kind || !bytes.Equal(plaintext, want) {
					return errors.New("resolved Runtime credential differs")
				}
				return nil
			})
		}); err != nil {
			t.Fatalf("use %s: %v", test.id, err)
		}
	}
	listed, err := service.List(ctx, "", 10)
	if err != nil || len(listed) != 5 || listed[0].CredentialID != "caido-bearer" ||
		listed[1].CredentialID != "interactsh-token" || listed[2].CredentialID != "otel-auth" || listed[3].CredentialID != "proxy-basic" ||
		listed[4].CredentialID != "proxy-bearer" {
		t.Fatalf("safe Runtime credential list = (%+v, %v)", listed, err)
	}
	if err := repository.VerifyStoredKey(ctx, cipher.KeyID()); err != nil {
		t.Fatalf("verify Runtime credential key: %v", err)
	}
	wrongCipher, _ := NewTokenCipher(bytes.Repeat([]byte{0x72}, 32))
	if err := repository.VerifyStoredKey(ctx, wrongCipher.KeyID()); !errors.Is(err, ErrKeyUnavailable) {
		t.Fatalf("wrong Runtime credential key error = %v", err)
	}
	if err := service.ValidateRuntimeCredential(ctx, "otel-auth", string(RuntimeCredentialProxyBearer)); !errors.Is(err, ErrRuntimeCredentialNotFound) {
		t.Fatalf("wrong kind validation error = %v", err)
	}
	for _, test := range []struct {
		name string
		user RuntimeCredentialUser
		kind RuntimeCredentialKind
		want error
	}{
		{"creator", RuntimeCredentialUser{UserID: "operator"}, RuntimeCredentialCaidoBearer, nil},
		{"other owner", RuntimeCredentialUser{UserID: "user-2"}, RuntimeCredentialCaidoBearer, ErrRuntimeCredentialNotFound},
		{"anonymous", RuntimeCredentialUser{}, RuntimeCredentialCaidoBearer, ErrRuntimeCredentialNotFound},
		{"operations", RuntimeCredentialUser{UserID: "user-2", Operations: true}, RuntimeCredentialCaidoBearer, nil},
		{"creator wrong kind", RuntimeCredentialUser{UserID: "operator"}, RuntimeCredentialProxyBearer, ErrRuntimeCredentialNotFound},
	} {
		err := service.ValidateRuntimeCredentialUse(ctx, test.user, "caido-bearer", string(test.kind))
		if test.want == nil && err != nil || test.want != nil && !errors.Is(err, test.want) {
			t.Fatalf("%s use validation error = %v, want %v", test.name, err, test.want)
		}
	}
	consumerErr := service.Use(ctx, "proxy-basic", []string{string(RuntimeCredentialProxyBasic)}, func(*RuntimeCredentialMaterial) error {
		return errors.New("consumer accidentally included basic-secret-never-persist")
	})
	if consumerErr == nil || strings.Contains(consumerErr.Error(), "basic-secret-never-persist") {
		t.Fatalf("unsafe consumer error = %v", consumerErr)
	}
	changed, _ := NewOTLPHeadersCredential(map[string]string{"Authorization": "changed-secret"})
	if _, err := service.Create(ctx, RuntimeCredentialCreateRequest{
		CredentialID: "otel-auth", Material: changed,
		IdempotencyKey: "runtime-create-otel", ActorID: "operator",
	}); !errors.Is(err, contracts.ErrIdempotencyConflict) || errors.Is(err, ErrRuntimeCredentialConflict) {
		t.Fatalf("changed replay error = %v", err)
	}

	for _, secret := range []struct {
		credentialID string
		value        string
	}{
		{credentialID: "otel-auth", value: otlpSecret},
		{credentialID: "proxy-basic", value: "basic-secret-never-persist"},
		{credentialID: "proxy-bearer", value: "bearer-secret-never-persist"},
		{credentialID: "caido-bearer", value: "caido-secret-never-persist"},
	} {
		var ciphertext, requestMAC []byte
		if err := pool.QueryRow(ctx, `
SELECT ciphertext, request_mac
FROM runtime_credentials
WHERE credential_id = $1`, secret.credentialID).Scan(&ciphertext, &requestMAC); err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(ciphertext, []byte(secret.value)) || bytes.Contains(requestMAC, []byte(secret.value)) {
			t.Fatalf("database state contains plaintext secret for %q", secret.credentialID)
		}
	}
	publicDigest := sha256.Sum256(otlp.canonical)
	var storedMAC []byte
	if err := pool.QueryRow(ctx, `SELECT request_mac FROM runtime_credentials WHERE credential_id = 'otel-auth'`).Scan(&storedMAC); err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(storedMAC, publicDigest[:]) {
		t.Fatal("stored replay authenticator is a public deterministic secret hash")
	}
	_, err = pool.Exec(ctx, `
INSERT INTO runtime_credentials (
    credential_id, credential_kind, encryption_schema_version,
    key_id, nonce, ciphertext, created_by, created_at
) VALUES (
    'corrupt-runtime', 'http-proxy-bearer@1',
    'contractor.runtime-credentials/v1', $1, $2, $3, 'operator', clock_timestamp()
)`, cipher.KeyID(), bytes.Repeat([]byte{0x01}, 12), bytes.Repeat([]byte{0x02}, 17))
	if err != nil {
		t.Fatal(err)
	}
	if err := service.Use(ctx, "corrupt-runtime", []string{string(RuntimeCredentialProxyBearer)}, func(*RuntimeCredentialMaterial) error {
		return nil
	}); !errors.Is(err, ErrCrypto) {
		t.Fatalf("corrupted Runtime credential error = %v", err)
	}

	deleted, err := service.Delete(ctx, "proxy-bearer", "operator")
	if err != nil || deleted.Replayed {
		t.Fatalf("delete unreferenced credential = (%+v, %v)", deleted, err)
	}
	replayedDelete, err := service.Delete(ctx, "proxy-bearer", "other-operator")
	if err != nil || !replayedDelete.Replayed {
		t.Fatalf("replay delete = (%+v, %v)", replayedDelete, err)
	}
	if _, err := service.Get(ctx, "proxy-bearer"); !errors.Is(err, ErrRuntimeCredentialNotFound) {
		t.Fatalf("deleted active lookup error = %v", err)
	}
	if _, err := repository.GetAnyRecord(ctx, "proxy-bearer"); err != nil {
		t.Fatalf("ambiguous-delete retention row missing: %v", err)
	}
	if stored, err := repository.CountStored(ctx); err != nil || stored != 6 {
		t.Fatalf("stored Runtime credential count after tombstone = (%d, %v)", stored, err)
	}
	if err := repository.VerifyStoredKey(ctx, wrongCipher.KeyID()); !errors.Is(err, ErrKeyUnavailable) {
		t.Fatalf("stored tombstone key mismatch error = %v", err)
	}
	if _, err := service.Create(ctx, RuntimeCredentialCreateRequest{
		CredentialID: "proxy-bearer", Material: bearer,
		IdempotencyKey: "runtime-recreate-bearer", ActorID: "operator",
	}); !errors.Is(err, ErrRuntimeCredentialConflict) {
		t.Fatalf("deleted ID recreation error = %v", err)
	}
	if replay, err := service.Create(ctx, RuntimeCredentialCreateRequest{
		CredentialID: "proxy-bearer", Material: bearer,
		IdempotencyKey: "runtime-create-bearer", ActorID: "operator",
	}); err != nil || !replay.Replayed {
		t.Fatalf("original create replay after delete = (%+v, %v)", replay, err)
	}
	for _, credentialID := range []string{"caido-bearer", "interactsh-token", "otel-auth", "proxy-basic"} {
		if result, err := service.Delete(ctx, credentialID, "operator"); err != nil || result.Replayed {
			t.Fatalf("delete %s = (%+v, %v)", credentialID, result, err)
		}
		if _, err := service.Get(ctx, credentialID); !errors.Is(err, ErrRuntimeCredentialNotFound) {
			t.Fatalf("deleted %s lookup error = %v", credentialID, err)
		}
	}

	_, err = pool.Exec(ctx, `UPDATE runtime_credentials SET created_by = 'changed' WHERE credential_id = 'otel-auth'`)
	assertRuntimeCredentialSQLState(t, err, persistencepostgres.SQLStateCheckViolation)
	_, err = pool.Exec(ctx, `UPDATE runtime_credentials SET deleted_by = NULL, deleted_at = NULL WHERE credential_id = 'proxy-bearer'`)
	assertRuntimeCredentialSQLState(t, err, persistencepostgres.SQLStateCheckViolation)
	_, err = pool.Exec(ctx, `UPDATE runtime_credentials SET deleted_by = 'another' WHERE credential_id = 'proxy-bearer'`)
	assertRuntimeCredentialSQLState(t, err, persistencepostgres.SQLStateCheckViolation)
	_, err = pool.Exec(ctx, `DELETE FROM runtime_credentials WHERE credential_id = 'proxy-bearer'`)
	assertRuntimeCredentialSQLState(t, err, persistencepostgres.SQLStateCheckViolation)
}

func TestRuntimeCredentialDeleteSerializesWithRuntimeConfigBindings(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedCredentialPool(t, ctx, databaseURL)
	barrier := NewLifecycleBarrier()
	repository := NewRuntimeCredentialRepository(pool)
	cipher, _ := NewTokenCipher(bytes.Repeat([]byte{0x73}, 32))
	now := time.Date(2026, 8, 31, 19, 0, 0, 0, time.UTC)
	service, err := NewRuntimeCredentialService(RuntimeCredentialServiceOptions{
		Pool: pool, Lease: leasetest.Hold(t, pool).Lease, Cipher: cipher, Usage: repository,
		Projects: projectstore.NewPostgresStore(pool), Audits: staticAuditDispatchHolds{}, Barrier: barrier,
		Now: func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{
		Pool: pool, RuntimeCredentials: service, Now: func() time.Time { return now },
		PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(ref string) bool { return ref == "otlp-http@1" }),
	})
	if err != nil {
		t.Fatal(err)
	}
	bindings, err := runtimeconfig.NewBindingService(service)
	if err != nil {
		t.Fatal(err)
	}
	management, err := runtimeconfig.NewManagementService(pool, publisher, bindings, agentprincipal.LabelHolders{})
	if err != nil {
		t.Fatal(err)
	}

	createCredential := func(id string) {
		t.Helper()
		material, _ := NewOTLPHeadersCredential(map[string]string{"Authorization": "Bearer " + id + "-secret"})
		if _, err := service.Create(ctx, RuntimeCredentialCreateRequest{
			CredentialID: id, Material: material, IdempotencyKey: "create-" + id, ActorID: "operator",
		}); err != nil {
			t.Fatal(err)
		}
	}
	publishConfig := func(name, credentialID string) runtimeconfig.Ref {
		t.Helper()
		document := []byte(fmt.Sprintf(`{
  "apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig",
  "metadata":{"name":%q,"version":"1"},
  "spec":{"worker":{"telemetry":{"adapter":"otlp-http@1","endpoint":"https://otel.example/v1/traces","credential":%q}}}
}`, name, credentialID))
		published, err := publisher.Publish(ctx, document, "publish-"+name, "operator")
		if err != nil {
			t.Fatal(err)
		}
		return published.Version.Ref
	}
	wrongKindMaterial, _ := NewHTTPProxyBasicCredential("proxy-user", "proxy-secret")
	if _, err := service.Create(ctx, RuntimeCredentialCreateRequest{
		CredentialID: "wrong-otel-kind", Material: wrongKindMaterial,
		IdempotencyKey: "create-wrong-otel-kind", ActorID: "operator",
	}); err != nil {
		t.Fatal(err)
	}
	wrongKindDocument := []byte(`{
  "apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig",
  "metadata":{"name":"wrong-otel-kind","version":"1"},
  "spec":{"worker":{"telemetry":{"adapter":"otlp-http@1","endpoint":"https://otel.example/v1/traces","credential":"wrong-otel-kind"}}}
}`)
	if _, err := publisher.Publish(ctx, wrongKindDocument, "publish-wrong-otel-kind", "operator"); !errors.Is(err, runtimeconfig.ErrInvalid) {
		t.Fatalf("wrong-kind RuntimeConfig publication error = %v", err)
	}
	if _, err := runtimeconfig.NewRepository(pool).GetVersion(ctx, "wrong-otel-kind", "1"); !errors.Is(err, runtimeconfig.ErrNotFound) {
		t.Fatalf("wrong-kind RuntimeConfig was persisted: %v", err)
	}

	createCredential("active-debug")
	activeRef := publishConfig("active-debug", "active-debug")
	activeCreated, err := management.CreateBinding(ctx, "debug", activeRef, "create-active-debug", "operator", now)
	if err != nil || activeCreated.Binding == nil {
		t.Fatalf("create active binding = (%+v, %v)", activeCreated, err)
	}
	if _, err := service.Delete(ctx, "active-debug", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
		t.Fatalf("delete active binding error = %v", err)
	}
	if _, err := management.DeleteBinding(
		ctx, activeCreated.Binding.Label, activeCreated.Binding.Revision, "delete-active-debug", "operator", now.Add(time.Second),
	); err != nil {
		t.Fatal(err)
	}
	if _, err := service.Delete(ctx, "active-debug", "operator"); err != nil {
		t.Fatalf("delete after unbind: %v", err)
	}
	if _, err := management.CreateBinding(
		ctx, "stale-debug", activeRef, "create-stale-debug", "operator", now.Add(time.Second),
	); !errors.Is(err, runtimeconfig.ErrInvalid) {
		t.Fatalf("binding a config with a deleted credential error = %v", err)
	}

	createCredential("default-debug")
	defaultRef := publishConfig("default-debug", "default-debug")
	defaultBinding, err := runtimeconfig.NewRepository(pool).GetBinding(ctx, runtimeconfig.DefaultLabel)
	if err != nil {
		t.Fatal(err)
	}
	defaultRebound, err := management.Rebind(
		ctx, runtimeconfig.DefaultLabel, defaultBinding.Revision, defaultRef,
		"rebind-default-debug", "operator", now.Add(2*time.Second),
	)
	if err != nil || defaultRebound.Binding == nil {
		t.Fatalf("bind default RuntimeConfig: (%+v, %v)", defaultRebound, err)
	}
	defaultBinding = *defaultRebound.Binding
	if _, err := service.Delete(ctx, "default-debug", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
		t.Fatalf("delete credential referenced by default binding error = %v", err)
	}
	builtInRef := runtimeconfig.Ref{
		Name: runtimeconfig.BuiltInName, Version: runtimeconfig.BuiltInVersion, Digest: runtimeconfig.BuiltInDigest,
	}
	if _, err := management.Rebind(
		ctx, runtimeconfig.DefaultLabel, defaultBinding.Revision, builtInRef,
		"restore-default-debug", "operator", now.Add(3*time.Second),
	); err != nil {
		t.Fatalf("restore default RuntimeConfig: %v", err)
	}
	if _, err := service.Delete(ctx, "default-debug", "operator"); err != nil {
		t.Fatalf("delete after restoring default binding: %v", err)
	}

	createCredential("run-debug")
	runRef := publishConfig("run-debug", "run-debug")
	runCreated, err := management.CreateBinding(
		ctx, "run-debug", runRef, "create-run-debug", "operator", now.Add(4*time.Second),
	)
	if err != nil || runCreated.Binding == nil {
		t.Fatalf("create run binding = (%+v, %v)", runCreated, err)
	}
	if err := service.WithCredentialReferences(ctx, func() error {
		tx, txErr := pool.Begin(ctx)
		if txErr != nil {
			return txErr
		}
		defer func() { _ = tx.Rollback(ctx) }()
		development, providerErr := NewStaticProvider(nil)
		if providerErr != nil {
			return providerErr
		}
		factory, providerErr := NewTransactionLookupFactory(development)
		if providerErr != nil {
			return providerErr
		}
		lookup, providerErr := runtimeconfig.BindTransactionLLMCredentialLookup(tx, factory)
		if providerErr != nil {
			return providerErr
		}
		store := runstore.NewRunCreationPostgresStore(tx, lookup, NewRuntimeCredentialRepository(tx), artifactpgtest.NewStorage())
		pinned, pinErr := store.PinRuntimeLabels(ctx, []string{"run-debug"}, resolved.RuntimeRequirements{})
		if pinErr != nil {
			return pinErr
		}
		if _, createErr := runstoretest.CreateRun(ctx, store.PostgresStore, runstore.CreateRunParams{
			LaneClass: resolved.LaneClassModel,
			RunID:     "run-runtime-credential", OwnerID: "user", WorkflowName: "workflow", WorkflowVersion: "1",
			WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: json.RawMessage(`{}`),
			Parameters: map[string]string{}, RuntimeConfig: pinned,
		}); createErr != nil {
			return createErr
		}
		return tx.Commit(ctx)
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := management.DeleteBinding(
		ctx, runCreated.Binding.Label, runCreated.Binding.Revision, "delete-run-debug", "operator", now.Add(5*time.Second),
	); err != nil {
		t.Fatal(err)
	}
	if _, err := service.Delete(ctx, "run-debug", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
		t.Fatalf("delete credential pinned only by Run error = %v", err)
	} else {
		var inUse *RuntimeCredentialInUseError
		if !errors.As(err, &inUse) || len(inUse.Usage.RunIDs) != 1 || inUse.Usage.RunIDs[0] != "run-runtime-credential" {
			t.Fatalf("Run credential usage = %+v", inUse)
		}
	}
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	if _, err := store.TransitionRun(
		ctx, "run-runtime-credential", runstore.RunInitializing, runstore.RunFailed,
		runstore.Reason{Code: "test_complete"},
	); err != nil {
		t.Fatal(err)
	}
	if _, err := service.Delete(ctx, "run-debug", "operator"); err != nil {
		t.Fatalf("delete Runtime credential after Run terminal: %v", err)
	}

	createCredential("allocation-debug")
	allocationRef := publishConfig("allocation-debug", "allocation-debug")
	allocationStore := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	allocationRun, err := runstoretest.CreateRun(ctx, allocationStore, runstore.CreateRunParams{
		LaneClass: resolved.LaneClassModel,
		RunID:     "run-allocation-credential", OwnerID: "user", WorkflowName: "workflow", WorkflowVersion: "1",
		WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: json.RawMessage(`{}`),
		Parameters: map[string]string{}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot(),
	})

	if err != nil {
		t.Fatal(err)
	}
	if _, err := allocationStore.TransitionRun(
		ctx, allocationRun.RunID, runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "ready"},
	); err != nil {
		t.Fatal(err)
	}
	if _, err := allocationStore.TransitionRun(
		ctx, allocationRun.RunID, runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"},
	); err != nil {
		t.Fatal(err)
	}
	allocationStage, err := allocationStore.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{
		LaneClass:        resolved.LaneClassModel,
		StageExecutionID: "stage-allocation-credential", RunID: allocationRun.RunID,
		StageName: "allocation", Attempt: 1,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: json.RawMessage(`{}`),
		StageContextSchemaVersion: contracts.APIVersion,
		StageContext: runstore.StageContextSnapshot{
			Parameters: map[string]string{}, Artifacts: map[string]runstore.PinnedContextArtifact{},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	gateway := llmgateway.LLMGatewayConfigRef{
		GatewayID: "local-litellm", Version: "1", Digest: "sha256:" + strings.Repeat("b", 64),
	}
	allocationConfig := &runstore.AllocationRuntimeConfiguration{
		ModelPolicy: contracts.ModelPolicyRef{
			PolicyID: "worker", Version: "1", Digest: "sha256:" + strings.Repeat("c", 64),
		},
		Origins: runtimeconfig.ResolvedRuntimeConfigOrigins{
			LLMGateway: &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerWorkflow},
			WorkerTelemetry: &runtimeconfig.RuntimeFieldOrigin{
				Layer: runtimeconfig.LayerAgentLabels, Configs: []runtimeconfig.Ref{allocationRef},
			},
		},
		Provenance: runtimesettings.ResolvedRuntimeConfigProvenance{
			Default: runtimesettings.RuntimeLabelBindingProvenance{
				Label: "default", BindingRevision: 1,
				Config: runtimesettings.RuntimeConfigRef{
					Name: runtimeconfig.BuiltInName, Version: runtimeconfig.BuiltInVersion,
					Digest: runtimeconfig.BuiltInDigest,
				},
			},
			RunLabels: []runtimesettings.RuntimeLabelBindingProvenance{},
			AgentLabels: []runtimesettings.RuntimeLabelBindingProvenance{{
				Label: "allocation-debug", BindingRevision: 1,
				Config: runtimesettings.RuntimeConfigRef{
					Name: allocationRef.Name, Version: allocationRef.Version, Digest: allocationRef.Digest,
				},
			}},
			RuntimeAdapters:  []runtimesettings.RuntimeAdapterRef{runtimesettings.RuntimeAdapterOTLPHTTP},
			LLMGatewayConfig: &gateway,
			RuntimeCredentialRefs: []runtimesettings.RuntimeCredentialRef{{
				CredentialID: "allocation-debug", Kind: runtimesettings.RuntimeCredentialOTLPHeaders,
			}},
		},
	}
	if err := allocationStore.RecordStageAllocation(ctx, runstore.StageAllocation{
		AllocationID: "allocation-runtime-credential", StageExecutionID: allocationStage.StageExecutionID,
		LogicalAgentName: "worker", Namespace: "worker",
		AgentTemplateRef: contracts.AgentTemplateRef{
			TemplateID: "worker", Version: "1", Digest: "sha256:" + strings.Repeat("d", 64),
		},
		WorkerRuntimeRef: contracts.WorkerRuntimeRef{RuntimeID: "adk", Version: "1"},
		RuntimeAgentID:   strings.Repeat("e", 64), RuntimeAgentInstanceID: "runtime-allocation-credential",
		RuntimeAgentLabelRevision:         1,
		RuntimeConfigurationSchemaVersion: runstore.AllocationRuntimeConfigurationSchemaVersion,
		RuntimeConfiguration:              allocationConfig,
		PerformanceCollectionPolicy:       reporting.PerformanceCollectionDisabled,
	}); err != nil {
		t.Fatal(err)
	}
	requireAllocationUsage := func(when string) {
		t.Helper()
		if _, err := service.Delete(ctx, "allocation-debug", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
			t.Fatalf("delete credential pinned only by %s error = %v", when, err)
		} else {
			var inUse *RuntimeCredentialInUseError
			if !errors.As(err, &inUse) || len(inUse.Usage.AllocationIDs) != 1 ||
				inUse.Usage.AllocationIDs[0] != "allocation-runtime-credential" || len(inUse.Usage.RunIDs) != 0 {
				t.Fatalf("allocation credential usage after %s = %+v", when, inUse)
			}
		}
	}
	requireAllocationUsage("a live allocation")
	// The allocation stays a reference after its Stage and Run end, until its
	// release completes.
	if err := allocationStore.EnterAborting(ctx, runstore.EnterAbortingParams{
		StageExecutionID: allocationStage.StageExecutionID, ExpectedState: runstore.StagePreparing,
		TerminationSchemaVersion: contracts.APIVersion, Termination: runstore.StageTermination{
			Outcome: runstore.TerminationInterrupted, Code: "runtime_unavailable", Message: "Runtime Agent became unavailable",
			Retryable: true, Phase: runstore.TerminationPreparing, OccurredAt: now,
		},
		AbortID: "abort-allocation-credential", Deadline: now.Add(time.Minute), Reason: runstore.Reason{Code: "stage_interrupted"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := allocationStore.CompleteStageTermination(ctx, allocationStage.StageExecutionID); err != nil {
		t.Fatal(err)
	}
	if _, err := allocationStore.RecordStageTransitionDecision(ctx, runstore.RecordStageTransitionDecisionParams{
		SourceExecutionID: allocationStage.StageExecutionID, RunID: allocationRun.RunID, Action: runstore.StageTransitionFail,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := allocationStore.TransitionRun(
		ctx, allocationRun.RunID, runstore.RunRunning, runstore.RunFailed, runstore.Reason{Code: "stage_failed"},
	); err != nil {
		t.Fatal(err)
	}
	requireAllocationUsage("an unreleased allocation of a terminal Run")
	if err := allocationStore.MarkStageAllocationReleased(ctx, "allocation-runtime-credential"); err != nil {
		t.Fatal(err)
	}
	if _, err := service.Delete(ctx, "allocation-debug", "operator"); err != nil {
		t.Fatalf("delete Runtime credential after allocation release: %v", err)
	}

	createCredential("race-debug")
	raceRef := publishConfig("race-debug", "race-debug")
	start := make(chan struct{})
	var binding runtimeconfig.Binding
	var bindingErr, deleteErr error
	var wait sync.WaitGroup
	wait.Add(2)
	go func() {
		defer wait.Done()
		<-start
		created, err := management.CreateBinding(
			ctx, "race", raceRef, "create-race-debug", "operator", now.Add(time.Minute),
		)
		bindingErr = err
		if err == nil && created.Binding != nil {
			binding = *created.Binding
		}
	}()
	go func() {
		defer wait.Done()
		<-start
		_, deleteErr = service.Delete(ctx, "race-debug", "operator")
	}()
	close(start)
	wait.Wait()
	switch {
	case bindingErr == nil && errors.Is(deleteErr, ErrRuntimeCredentialInUse):
		if binding.Label != "race" {
			t.Fatalf("successful binding has no result: %+v", binding)
		}
		if _, err := service.Get(ctx, "race-debug"); err != nil {
			t.Fatalf("binding won but credential is inactive: %v", err)
		}
		if _, err := management.DeleteBinding(
			ctx, binding.Label, binding.Revision, "delete-race-debug", "operator", now.Add(2*time.Minute),
		); err != nil {
			t.Fatal(err)
		}
	case deleteErr == nil && errors.Is(bindingErr, runtimeconfig.ErrInvalid):
		if _, err := runtimeconfig.NewRepository(pool).GetBinding(ctx, "race"); !errors.Is(err, runtimeconfig.ErrNotFound) {
			t.Fatalf("delete won but dangling binding exists: %v", err)
		}
	default:
		t.Fatalf("binding/delete race outcomes = (binding=%v, delete=%v)", bindingErr, deleteErr)
	}
}

func assertRuntimeCredentialSQLState(t *testing.T, err error, want string) {
	t.Helper()
	var postgresError *pgconn.PgError
	if !errors.As(err, &postgresError) || postgresError.Code != want {
		t.Fatalf("PostgreSQL error = %v, want SQLSTATE %s", err, want)
	}
}

func TestInteractshCredentialDeletionIsFencedByPublishedBindings(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedCredentialPool(t, ctx, databaseURL)
	barrier := NewLifecycleBarrier()
	repository := NewRuntimeCredentialRepository(pool)
	cipher, _ := NewTokenCipher(bytes.Repeat([]byte{0x73}, 32))
	now := time.Date(2026, 8, 31, 19, 0, 0, 0, time.UTC)
	service, err := NewRuntimeCredentialService(RuntimeCredentialServiceOptions{
		Pool: pool, Lease: leasetest.Hold(t, pool).Lease, Cipher: cipher, Usage: repository,
		Projects: projectstore.NewPostgresStore(pool), Audits: staticAuditDispatchHolds{}, Barrier: barrier,
		Now: func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{
		Pool: pool, RuntimeCredentials: service, Now: func() time.Time { return now },
		PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(ref string) bool { return ref == "otlp-http@1" }),
	})
	if err != nil {
		t.Fatal(err)
	}
	bindings, err := runtimeconfig.NewBindingService(service)
	if err != nil {
		t.Fatal(err)
	}
	management, err := runtimeconfig.NewManagementService(pool, publisher, bindings, agentprincipal.LabelHolders{})
	if err != nil {
		t.Fatal(err)
	}

	createCredential := func(id string) {
		t.Helper()
		material, _ := NewInteractshTokenCredential(id + "-secret")
		if _, err := service.Create(ctx, RuntimeCredentialCreateRequest{
			CredentialID: id, Material: material, IdempotencyKey: "create-" + id, ActorID: "operator",
		}); err != nil {
			t.Fatal(err)
		}
	}
	publishConfig := func(name, credentialID string) runtimeconfig.Ref {
		t.Helper()
		document := []byte(fmt.Sprintf(`{
  "apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig",
  "metadata":{"name":%q,"version":"1"},
  "spec":{"worker":{"interactsh":{"adapter":"interactsh-http@1","endpoint":"https://oast.example","credential":%q}}}
}`, name, credentialID))
		published, err := publisher.Publish(ctx, document, "publish-"+name, "operator")
		if err != nil {
			t.Fatal(err)
		}
		return published.Version.Ref
	}
	wrongKindMaterial, _ := NewHTTPProxyBasicCredential("proxy-user", "proxy-secret")
	if _, err := service.Create(ctx, RuntimeCredentialCreateRequest{
		CredentialID: "wrong-otel-kind", Material: wrongKindMaterial,
		IdempotencyKey: "create-wrong-otel-kind", ActorID: "operator",
	}); err != nil {
		t.Fatal(err)
	}
	wrongKindDocument := []byte(`{
  "apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig",
  "metadata":{"name":"wrong-otel-kind","version":"1"},
  "spec":{"worker":{"interactsh":{"adapter":"interactsh-http@1","endpoint":"https://oast.example","credential":"wrong-otel-kind"}}}
}`)
	if _, err := publisher.Publish(ctx, wrongKindDocument, "publish-wrong-otel-kind", "operator"); !errors.Is(err, runtimeconfig.ErrInvalid) {
		t.Fatalf("wrong-kind RuntimeConfig publication error = %v", err)
	}
	if _, err := runtimeconfig.NewRepository(pool).GetVersion(ctx, "wrong-otel-kind", "1"); !errors.Is(err, runtimeconfig.ErrNotFound) {
		t.Fatalf("wrong-kind RuntimeConfig was persisted: %v", err)
	}

	createCredential("active-debug")
	activeRef := publishConfig("active-debug", "active-debug")
	activeCreated, err := management.CreateBinding(ctx, "debug", activeRef, "create-active-debug", "operator", now)
	if err != nil || activeCreated.Binding == nil {
		t.Fatalf("create active binding = (%+v, %v)", activeCreated, err)
	}
	if _, err := service.Delete(ctx, "active-debug", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
		t.Fatalf("delete active binding error = %v", err)
	}
	if _, err := management.DeleteBinding(
		ctx, activeCreated.Binding.Label, activeCreated.Binding.Revision, "delete-active-debug", "operator", now.Add(time.Second),
	); err != nil {
		t.Fatal(err)
	}
	if _, err := service.Delete(ctx, "active-debug", "operator"); err != nil {
		t.Fatalf("delete after unbind: %v", err)
	}
	if _, err := management.CreateBinding(
		ctx, "stale-debug", activeRef, "create-stale-debug", "operator", now.Add(time.Second),
	); !errors.Is(err, runtimeconfig.ErrInvalid) {
		t.Fatalf("binding a config with a deleted credential error = %v", err)
	}

	createCredential("default-debug")
	defaultRef := publishConfig("default-debug", "default-debug")
	defaultBinding, err := runtimeconfig.NewRepository(pool).GetBinding(ctx, runtimeconfig.DefaultLabel)
	if err != nil {
		t.Fatal(err)
	}
	defaultRebound, err := management.Rebind(
		ctx, runtimeconfig.DefaultLabel, defaultBinding.Revision, defaultRef,
		"rebind-default-debug", "operator", now.Add(2*time.Second),
	)
	if err != nil || defaultRebound.Binding == nil {
		t.Fatalf("bind default RuntimeConfig: (%+v, %v)", defaultRebound, err)
	}
	defaultBinding = *defaultRebound.Binding
	if _, err := service.Delete(ctx, "default-debug", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
		t.Fatalf("delete credential referenced by default binding error = %v", err)
	}
	builtInRef := runtimeconfig.Ref{
		Name: runtimeconfig.BuiltInName, Version: runtimeconfig.BuiltInVersion, Digest: runtimeconfig.BuiltInDigest,
	}
	if _, err := management.Rebind(
		ctx, runtimeconfig.DefaultLabel, defaultBinding.Revision, builtInRef,
		"restore-default-debug", "operator", now.Add(3*time.Second),
	); err != nil {
		t.Fatalf("restore default RuntimeConfig: %v", err)
	}
	if _, err := service.Delete(ctx, "default-debug", "operator"); err != nil {
		t.Fatalf("delete after restoring default binding: %v", err)
	}

}

// TestRuntimeCredentialPostgresDeleteRefusesAProjectHTTPTarget checks the Project
// arm of Runtime credential usage on PostgreSQL: projectstore reports the
// Projects whose HTTP target names the credential, deletion refuses with
// their IDs, and succeeds once no Project targets it.
func TestRuntimeCredentialPostgresDeleteRefusesAProjectHTTPTarget(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	pool := isolatedCredentialPool(t, ctx, databaseURL)
	service := newTargetCredentialService(t, pool, staticAuditDispatchHolds{})
	material, err := NewHTTPOriginBearerCredential("origin-secret-never-persist")
	if err != nil {
		t.Fatal(err)
	}
	defer material.Destroy()
	const credentialID = "origin-project"
	if _, err := service.Create(ctx, RuntimeCredentialCreateRequest{
		CredentialID: credentialID, Material: material,
		IdempotencyKey: "create-" + credentialID, ActorID: targetCredentialOwner,
	}); err != nil {
		t.Fatal(err)
	}
	projects := projectstore.NewPostgresStore(pool)
	project, _, err := projects.Create(ctx, projectstore.CreateParams{
		ProjectID: "project-target-usage", OwnerID: targetCredentialOwner, Kind: projectstore.KindProject,
		Name: "Target usage", IdempotencyKey: "project-target-usage", RequestDigest: raceDigest("4"),
	})
	if err != nil {
		t.Fatal(err)
	}
	targeted, err := projects.Update(ctx, projectstore.UpdateParams{
		ProjectID: project.ProjectID, OwnerID: project.OwnerID, ExpectedRevision: project.Revision,
		Name: project.Name, HTTPTarget: &runtimesettings.HTTPOriginTargetRef{
			URL: "https://app.example.test/api",
			Credential: &runtimesettings.RuntimeCredentialRef{
				CredentialID: credentialID, Kind: runtimesettings.RuntimeCredentialOriginBearer,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var inUse *RuntimeCredentialInUseError
	if _, err := service.Delete(ctx, credentialID, targetCredentialOwner); !errors.As(err, &inUse) ||
		!slices.Equal(inUse.Usage.ProjectIDs, []string{project.ProjectID}) {
		t.Fatalf("delete a Project's target credential = %v, usage %+v", err, inUse)
	}
	if _, err := projects.Update(ctx, projectstore.UpdateParams{
		ProjectID: project.ProjectID, OwnerID: project.OwnerID, ExpectedRevision: targeted.Revision, Name: project.Name,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := service.Delete(ctx, credentialID, targetCredentialOwner); err != nil {
		t.Fatalf("delete a credential no Project targets: %v", err)
	}
}
