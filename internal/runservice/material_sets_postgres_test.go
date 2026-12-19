package runservice

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestPostgresMaterialSetsCountMountsPerWorkspace(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx := t.Context()
	pool := isolatedRunServicePool(t, ctx, databaseURL)
	service := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	owner := artifacts.MaterialAuthority{OwnerID: "material-owner"}
	user, err := service.User(owner.OwnerID)
	if err != nil {
		t.Fatal(err)
	}
	members := make([]contracts.MaterialDescriptor, contracts.MaxSelectedMaterials)
	for i := range members {
		m := writeExact(t, ctx, user, "reports", fmt.Sprintf("report-%02d", i), "text/plain", []byte("text"))
		members[i] = contracts.MaterialDescriptor{ScopeKind: "user", ScopeID: owner.OwnerID, Ref: m.Ref, Digest: m.Digest, MediaType: m.MediaType, SizeBytes: m.SizeBytes}
	}
	selection := func(name string, items []contracts.MaterialDescriptor) contracts.ArtifactRef {
		t.Helper()
		raw, err := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: items})
		if err != nil {
			t.Fatal(err)
		}
		return writeExact(t, ctx, user, "sets", name, "application/json", raw).Ref
	}
	first := selection("first", members[:17])
	shared := selection("shared", members[16:])
	disjoint := selection("disjoint", members[17:])
	stage := func(slots ...string) resolved.ResolvedStage {
		c := resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{}, Workspace: &resolved.WorkspaceContext{}}
		for _, slot := range slots {
			alias := "alias-" + slot
			c.Artifacts[alias] = resolved.ContextArtifact{Namespace: "inputs", Name: slot}
			c.Workspace.Sets = append(c.Workspace.Sets, resolved.WorkspaceSource{Artifact: alias, Target: slot})
		}
		return resolved.ResolvedStage{Context: c}
	}
	together := map[string]resolved.ResolvedStage{"both": stage("left", "right")}
	separate := map[string]resolved.ResolvedStage{"one": stage("left"), "two": stage("right")}
	for _, tc := range []struct {
		name     string
		stages   map[string]resolved.ResolvedStage
		second   contracts.ArtifactRef
		overflow bool
	}{
		{"shared-in-one", together, shared, true},
		{"at-limit", together, disjoint, false},
		{"shared-across-stages", separate, shared, false},
		{"optional-absent", together, contracts.ArtifactRef{}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			workflow := resolved.ResolvedWorkflow{Stages: tc.stages, Inputs: map[string]resolved.ArtifactSlot{
				"left":  {Required: true, MaterialSet: true, MediaTypes: []string{"text/plain"}},
				"right": {MaterialSet: true, MediaTypes: []string{"text/plain"}},
			}}
			inputs := map[string]contracts.ArtifactRef{"left": first}
			if tc.second.Revision != nil {
				inputs["right"] = tc.second
			}
			budget := &contracts.MaterialBudget{}
			_, err := checkWorkflowInputs(ctx, service, workflow, inputs, owner, func(string) (artifacts.Scope, error) {
				return artifacts.UserScope(owner.OwnerID)
			}, nil, nil, budget, nil)
			if tc.overflow {
				if !errors.Is(err, ErrInvalid) || len(budget.Materials()) != 32 {
					t.Fatalf("33 mounts of 32 sources: %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestPostgresMaterialSetsUseOrdinaryRunCreationAndAtomicRejection(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	pool := isolatedRunServicePool(t, ctx, databaseURL)
	options, lose := selectionFixture(t, pool)
	store := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	user, _ := store.User("material-owner")
	members := make([]contracts.MaterialDescriptor, 33)
	for i := range members {
		m := writeExact(t, ctx, user, "reports", fmt.Sprintf("report-%02d", i), "text/plain", []byte(fmt.Sprint("exact source ", i)))
		members[i] = contracts.MaterialDescriptor{ScopeKind: "user", ScopeID: "material-owner", Ref: m.Ref, Digest: m.Digest, MediaType: m.MediaType, SizeBytes: m.SizeBytes}
	}
	service, e := New(options)
	if e != nil {
		t.Fatal(e)
	}
	for _, scenario := range []struct {
		name    string
		count   int
		invalid bool
	}{{"one", 1, false}, {"seventeen", 17, false}, {"ceiling", 32, false}, {"overflow", 33, true}, {"required-empty", 0, true}, {"duplicate", 2, false}, {"foreign", 2, true}, {"hidden", 2, true}, {"media", 2, true}, {"metadata", 2, true}, {"size-mismatch", 2, true}, {"missing", 2, true}, {"versionless", 1, true}, {"lost-response", 17, false}, {"pair-ceiling", 17, false}, {"pair-overflow", 17, true}, {"pair-bytes", 17, true}, {"singleton-overflow", 32, true}, {"singleton-duplicate", 32, false}} {
		t.Run(scenario.name, func(t *testing.T) {
			selected := append([]contracts.MaterialDescriptor{}, members[:scenario.count]...)
			switch scenario.name {
			case "duplicate":
				selected[1] = selected[0]
			case "foreign":
				selected[1].ScopeID = "foreign-owner"
			case "hidden":
				selected[1].Ref.Namespace = "skills"
			case "media":
				selected[1].MediaType = "application/zip"
			case "size-mismatch":
				selected[1].SizeBytes++
			case "metadata":
				selected[1].Digest = testDigest("0")
			case "missing":
				selected[1].Ref.Name = "missing"
			}
			raw, e := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: selected})
			if e != nil {
				t.Fatal(e)
			}
			if scenario.name == "pair-bytes" {
				raw = append(raw, []byte(strings.Repeat(" ", 600000))...)
			}
			source := writeExact(t, ctx, user, "selections", scenario.name, "application/json", raw)
			params := PublicCreateParams{OwnerID: "material-owner", Workflow: "nuclei-target@1", Parameters: map[string]string{"target": "https://fixture.invalid/"}, Inputs: map[string]contracts.ArtifactRef{"materials": source.Ref}, IdempotencyKey: "set-" + scenario.name, NewRunID: func() (string, error) { return "run-set-" + scenario.name, nil }}
			if scenario.name == "pair-ceiling" || scenario.name == "pair-overflow" || scenario.name == "pair-bytes" {
				stop := 32
				if scenario.name == "pair-overflow" {
					stop = 33
				}
				secondRaw, _ := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: members[16:stop]})
				if scenario.name == "pair-bytes" {
					secondRaw = append(secondRaw, []byte(strings.Repeat(" ", 600000))...)
				}
				second := writeExact(t, ctx, user, "selections", scenario.name+"-second", "application/json", secondRaw)
				params.Inputs["second"] = second.Ref
			}
			if scenario.name == "singleton-overflow" {
				params.Inputs["singleton"] = members[32].Ref
			}
			if scenario.name == "singleton-duplicate" {
				params.Inputs["singleton"] = members[0].Ref
			}
			if scenario.name == "versionless" {
				source.Ref.Revision = nil
				params.Inputs["materials"] = source.Ref
			}
			if scenario.name == "lost-response" {
				lose()
			}
			made, e := service.CreatePublic(ctx, params)
			if scenario.name == "lost-response" {
				if !errors.Is(e, io.ErrUnexpectedEOF) {
					t.Fatal("missing acknowledgement fault", e)
				}
				// A fresh service instance must reconcile the original receipt
				// before touching mutable context or choosing another Run ID.
				service, e = New(options)
				if e != nil {
					t.Fatal(e)
				}
				made, e = service.CreatePublic(ctx, params)
				if e != nil || !made.Replayed || made.Run.RunID != "run-set-lost-response" {
					t.Fatal(made, e)
				}
			}

			if scenario.invalid {
				if e == nil {
					t.Fatal("invalid set dispatched")
				}
				if (scenario.name == "metadata" || scenario.name == "size-mismatch") && (!errors.Is(e, contracts.ErrExactArtifactMismatch) || !errors.Is(e, contracts.ErrValidation)) {
					t.Fatalf("expected permanent descriptor mismatch: %v", e)
				}
				var n int
				if e := pool.QueryRow(ctx, "SELECT count(*) FROM workflow_runs WHERE run_id=$1", "run-set-"+scenario.name).Scan(&n); e != nil || n != 0 {
					t.Fatalf("partial Run=%d %v", n, e)
				}
				return
			}
			if e != nil || !made.Created && scenario.name != "lost-response" {
				t.Fatal(made, e)
			}
			run, _ := store.Run(made.Run.RunID)
			view, e := run.Read(ctx, contracts.ArtifactRef{Namespace: "inputs", Name: "materials"})
			if e != nil {
				t.Fatal(e)
			}
			local, e := contracts.DecodeMaterialSet(view.Payload.Data)
			if e != nil {
				t.Fatal(e)
			}
			want := scenario.count
			if scenario.name == "duplicate" {
				want = 1
			}
			if len(local.Materials) != want {
				t.Fatal("set size", len(local.Materials), want)
			}
			for _, m := range local.Materials {
				if m.ScopeKind != "run" || m.ScopeID != made.Run.RunID || m.Ref.Namespace != "material-inputs" {
					t.Fatal("not a readable local member", m)
				}
				read, e := run.Read(ctx, m.Ref)
				if e != nil || m.Exact().Verify(read.Exact()) != nil {
					t.Fatal("unreadable exact member", e)
				}
			}
			lineage, e := run.DescribeForkSources(ctx, "inputs", []string{"materials"}, artifacts.LineageInputFork)
			if e != nil || len(lineage) != 1 || !lineage[0].Source.SameExact(source.Ref) {
				t.Fatal("repeat lost original selection", lineage, e)
			}
			replay, e := service.CreatePublic(ctx, params)
			if e != nil || !replay.Replayed || replay.Run.RunID != made.Run.RunID {
				t.Fatal("response loss changed identity", replay, e)
			}
			var versions int
			if e := pool.QueryRow(ctx, "SELECT count(*) FROM artifact_versions WHERE media_type='text/plain'").Scan(&versions); e != nil || versions != 33 {
				t.Fatalf("material fork duplicated content versions: versions=%d err=%v", versions, e)
			}
		})
	}
}

func TestSharedPostgresRetainedSingletonSharesOriginalMaterialSetBudget(t *testing.T) {
	f := newCommonTaskRunFixture(t, false)
	ctx := t.Context()
	art := artifacts.NewService(artifactpgtest.NewStorage().Repository(f.pool))
	project, _ := art.Project("task-run-project")
	members := []contracts.MaterialDescriptor{{ScopeKind: "project", ScopeID: "task-run-project", Ref: f.source.Ref, Digest: f.source.Digest, MediaType: f.source.MediaType, SizeBytes: f.source.SizeBytes}}
	for i := 1; i < 33; i++ {
		// Identical bytes must still count once for each independent source.
		m := writeExact(t, ctx, project, "reports", fmt.Sprint("independent-", i), "text/plain", []byte("exact selected bytes"))
		members = append(members, contracts.MaterialDescriptor{ScopeKind: "project", ScopeID: "task-run-project", Ref: m.Ref, Digest: m.Digest, MediaType: m.MediaType, SizeBytes: m.SizeBytes})
	}
	data, _ := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: members[:32]})
	set := writeExact(t, ctx, project, "selections", "ceiling", "application/json", data)
	projectScope, _ := artifacts.ProjectScope("task-run-project")
	auditScope, _ := artifacts.AuditScope(f.audit.AuditID)
	retained, err := art.Fork(ctx, artifacts.Fork{Kind: artifacts.LineageAuditInput, Source: projectScope, SourceRef: set.Ref, Target: auditScope, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: "set"}, Frozen: true})
	if err != nil {
		t.Fatal(err)
	}
	workflow := resolved.ResolvedWorkflow{Inputs: map[string]resolved.ArtifactSlot{"materials": {MaterialSet: true, Required: true, MediaTypes: []string{"text/plain"}}, "singleton": {MediaTypes: []string{"text/plain"}}}}
	authority := artifacts.MaterialAuthority{OwnerID: "owner", ProjectID: "task-run-project", AuditID: f.audit.AuditID}
	for _, overflow := range []bool{false, true} {
		t.Run(fmt.Sprint("overflow=", overflow), func(t *testing.T) {
			singleton := contracts.ArtifactRef{Namespace: "inputs", Name: "selected"}
			owned, _ := art.Scoped(auditScope)
			meta, err := owned.Metadata(ctx, singleton)
			if err != nil {
				t.Fatal(err)
			}
			singleton = meta.Ref
			if overflow {
				fork, err := art.Fork(ctx, artifacts.Fork{Kind: artifacts.LineageAuditInput, Source: projectScope, SourceRef: members[32].Ref, Target: auditScope, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: "extra"}, Frozen: true})
				if err != nil {
					t.Fatal(err)
				}
				singleton = fork.TargetRef
			}
			budget := &contracts.MaterialBudget{}
			_, err = checkWorkflowInputs(ctx, art, workflow, map[string]contracts.ArtifactRef{"materials": retained.TargetRef, "singleton": singleton}, authority, func(string) (artifacts.Scope, error) { return auditScope, nil }, nil, nil, budget, nil)
			if overflow {
				if err == nil {
					t.Fatal("33 independent equal-byte sources were merged")
				}
				return
			}
			if err != nil || len(budget.Materials()) != 32 {
				t.Fatalf("retained alias changed original count: %d %v", len(budget.Materials()), err)
			}

			created, err := f.service.CreateAudit(ctx, f.params)
			if err != nil {
				t.Fatal(err)
			}
			alias := contracts.MaterialDescriptor{ScopeKind: "audit", ScopeID: f.audit.AuditID, Ref: meta.Ref, Digest: meta.Digest, MediaType: meta.MediaType, SizeBytes: meta.Size}
			aliasData, _ := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{alias}})
			second, err := art.CreateFrozen(ctx, auditScope, contracts.ArtifactRef{Namespace: "selections", Name: "retained-alias"}, artifacts.Payload{MediaType: "application/json", Data: aliasData})
			if err != nil {
				t.Fatal(err)
			}
			for slot, ref := range map[string]contracts.ArtifactRef{"set-first": retained.TargetRef, "set-alias": second.Ref} {
				checked, err := art.CheckInputMaterials(ctx, authority, []artifacts.MaterialInput{{Name: slot, Source: auditScope, Ref: ref, Set: true, Required: true, Research: true, MediaTypes: []string{"text/plain"}}}, budget)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := art.MaterializeInputs(ctx, created.Run.RunID, checked); err != nil {
					t.Fatalf("same original in different retained sets: %v", err)
				}
			}
		})
	}
}

func selectionFixture(t *testing.T, pool *pgxpool.Pool) (Options, func()) {
	t.Helper()
	runs := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	root := t.TempDir()
	for _, dir := range []string{"workflows", "agent-templates", "instructions", "model-policies", "llm-gateways", "audit-profiles"} {
		if e := os.MkdirAll(filepath.Join(root, dir), 0700); e != nil {
			t.Fatal(e)
		}
	}
	for _, file := range []string{"workflows/nuclei.yaml", "agent-templates/nuclei.yaml", "instructions/scan.md"} {
		raw, e := os.ReadFile(filepath.Join("..", "config", "testdata", "scan-catalog", file))
		if e != nil {
			t.Fatal(e)
		}
		text := string(raw)
		if strings.HasPrefix(file, "workflows/") {
			text = strings.Replace(text, "inputs: {}", "inputs:\n    materials: {required: true, materialSet: true, mediaTypes: [text/plain]}\n    second: {required: false, materialSet: true, mediaTypes: [text/plain]}\n    singleton: {required: false, mediaTypes: [text/plain]}", 1)
		}
		if e := os.WriteFile(filepath.Join(root, file), []byte(text), 0600); e != nil {
			t.Fatal(e)
		}
	}
	manager, _, e := configload.NewManager(config.ManagerOptions{OperatorRoot: root, ManagedRoot: filepath.Join(t.TempDir(), "managed")})
	if e != nil {
		t.Fatal(e)
	}
	lostResponse := false
	transaction := postgresPublicTransaction(pool)
	options := Options{Runs: runs, Workflows: manager, LLMCredentials: emptyCredentialLookup{}, CredentialGuard: openCredentialGuard{}, RuntimeCredentials: acceptRuntimeCredentials{}, Projects: projectstore.NewPostgresStore(pool), PublicTransaction: func(ctx context.Context, fn func(PublicRunWriter, *artifacts.Service, RuntimeCredentialValidator) error) error {
		err := transaction(ctx, fn)
		if err == nil && lostResponse {
			lostResponse = false
			return io.ErrUnexpectedEOF
		}
		return err
	}}
	return options, func() { lostResponse = true }
}

func TestSharedPostgresProjectMaterialSelection(t *testing.T) {
	url := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if url == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx := t.Context()
	pool := isolatedRunServicePool(t, ctx, url)
	opts, lose := selectionFixture(t, pool)
	service, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}
	storage := artifacts.NewService(artifactpgtest.NewStorage().Repository(pool))
	id := "selection-project"
	projects := projectstore.NewPostgresStore(pool)
	for _, pid := range []string{id, "other"} {
		_, _, err := projects.Create(ctx, projectstore.CreateParams{ProjectID: pid, OwnerID: "selection-owner", Kind: projectstore.KindProject, Name: pid, IdempotencyKey: pid, RequestDigest: testDigest("1")})
		if err != nil {
			t.Fatal(err)
		}
	}
	project, _ := storage.Project(id)
	other, _ := storage.Project("other")
	refs := []contracts.ArtifactRef{}
	for i := range 33 {
		ref := contracts.ArtifactRef{Namespace: "reports", Name: fmt.Sprintf("doc-%02d", max(1, i))}
		var prev *string
		if i == 1 {
			prev = refs[0].Revision
		}
		w, err := project.Write(ctx, ref, artifacts.Payload{MediaType: "text/plain", Data: []byte(fmt.Sprint("observation ", i))}, prev)
		if err != nil {
			t.Fatal(err)
		}
		refs = append(refs, w.Ref)
	}
	params := func(k string, selected []contracts.ArtifactRef) PublicCreateParams {
		return PublicCreateParams{OwnerID: "selection-owner", ProjectID: &id, Workflow: "nuclei-target@1", Parameters: map[string]string{"target": "https://fixture.invalid/"}, Inputs: map[string]contracts.ArtifactRef{}, MaterialSets: map[string][]contracts.ArtifactRef{"materials": selected}, IdempotencyKey: k, NewRunID: func() (string, error) { return "selection-" + k, nil }}
	}
	reject := func(t *testing.T, p PublicCreateParams) {
		t.Helper()
		if _, err := service.CreatePublic(ctx, p); err == nil {
			t.Fatal("invalid selection accepted")
		}
		var n int
		rid, _ := p.NewRunID()
		if e := pool.QueryRow(ctx, "SELECT (SELECT count(*) FROM workflow_runs WHERE run_id=$1)+(SELECT count(*) FROM artifact_bindings WHERE scope_kind='run' AND scope_id=$1)", rid).Scan(&n); e != nil || n != 0 {
			t.Fatal("partial run", n, e)
		}
	}
	raw := contractstest.ReadFile(t, "api", "testdata", "project-material-selection.json")
	var cases []struct {
		Name                                          string
		Extra                                         string
		Members                                       []int
		Valid, Optional, Versionless, Dual, Singleton bool
		Count                                         int
	}
	if err := json.Unmarshal(raw, &cases); err != nil || len(cases) < 8 {
		t.Fatal("shared selection cases", err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			members := make([]contracts.ArtifactRef, 0, len(c.Members))
			for _, i := range c.Members {
				members = append(members, refs[i].Clone())
			}
			p := params(c.Name, members)
			slot := "materials"
			if c.Optional {
				slot = "second"
				p.MaterialSets[slot] = members
				p.MaterialSets["materials"] = refs[:1]
			}
			if c.Extra != "" {
				p.MaterialSets[c.Extra] = members
			}
			if c.Dual {
				p.Inputs[slot] = refs[0]
			}
			if c.Singleton {
				p.Inputs["singleton"] = refs[32]
			}
			if c.Versionless {
				members[0].Revision = nil
			}
			if !c.Valid {
				reject(t, p)
				return
			}
			lose()
			if _, err := service.CreatePublic(ctx, p); !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Fatal("lost response", err)
			}
			fresh, err := New(opts)
			if err != nil {
				t.Fatal(err)
			}
			if c.Name == "deduplicate" {
				p.MaterialSets[slot] = refs[1:3]
			}
			made, err := fresh.CreatePublic(ctx, p)
			if err != nil || !made.Replayed {
				t.Fatal("replay", err)
			}
			store, _ := storage.Run(made.Run.RunID)
			original, err := runstore.OriginalInputSources(ctx, made.Run, store)
			if err != nil || original[slot].SourceScope != artifacts.ScopeRun {
				t.Fatal("selection source", err)
			}
			reader := NewRepeatReader(RepeatOptions{Artifacts: storage})
			inputs, err := reader.repeatInputsFromSources(ctx, made.Run, original, true)
			if err != nil || inputs[slot].Members == nil || len(inputs[slot].Members) != c.Count {
				t.Fatal("repeat verification", err, len(inputs[slot].Members))
			}
			p.MaterialSets[slot] = refs[32:]
			if _, e := fresh.CreatePublic(ctx, p); !errors.Is(e, contracts.ErrIdempotencyConflict) {
				t.Fatal("changed selection", e)
			}
		})
	}
	for name, invalid := range map[string]contracts.ArtifactRef{
		"foreign": writeExact(t, ctx, other, "reports", "alien", "text/plain", []byte("x")).Ref,
		"hidden":  writeExact(t, ctx, project, "reports", "memory.hidden", "text/plain", []byte("x")).Ref,
		"media":   writeExact(t, ctx, project, "reports", "zip", "application/zip", []byte("x")).Ref,
	} {
		reject(t, params(name, []contracts.ArtifactRef{refs[0], invalid}))
	}
	for _, bad := range []string{"unknown", "singleton"} {
		p := params(bad, refs[:1])
		p.MaterialSets[bad] = refs[:1]
		reject(t, p)
	}
	p := params("no-project", refs[:1])
	p.ProjectID = nil
	reject(t, p)
	var count int
	if err := pool.QueryRow(ctx, "select count(*) from artifact_bindings where scope_kind='project' and scope_id=$1", id).Scan(&count); err != nil || count != 34 {
		t.Fatal("unexpected project material", count, err)
	}
}
