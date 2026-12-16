package transform

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/operations"
	postgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

func owned(t *testing.T, ref, doc string, data map[string]artifacts.Payload, project bool, fixture ...*documentFixture) (*operations.Registry, operations.Call, *runstore.PostgresStore, artifacts.ScopedStore) {
	t.Helper()
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 1 }})
	storage := artifactpgtest.NewStorage()
	if _, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	root := configtest.CopyWithPolicies(t, "../../config/testdata/valid")
	if err := os.WriteFile(filepath.Join(root, "workflows", "operation.yaml"), []byte(doc), 0600); err != nil {
		t.Fatal(err)
	}
	if ref == contracts.SelectAction {
		for _, file := range []string{"order-copy.yaml", "order-read.yaml"} {
			data, err := os.ReadFile(filepath.Join("../../config/testdata/workflow-call", file))
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(filepath.Join(root, "workflows", file), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
	}
	fromRun := ref == contracts.DocumentApply || ref == contracts.DocumentRebase
	if fromRun {
		var definitions map[string]string
		if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &definitions); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "workflows", "producer.yaml"), []byte(definitions[contracts.DocumentMergeReview]), 0600); err != nil {
			t.Fatal(err)
		}
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := catalog.ResolveRunWorkflow(ctx, ref, nil)
	if err != nil {
		t.Fatal(err)
	}
	var projectID *string
	if project {
		id := "transform-project"
		if _, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{ProjectID: id, OwnerID: "owner", Kind: projectstore.KindProject, Name: "Transform fixture", IdempotencyKey: "create", RequestDigest: "sha256:" + strings.Repeat("a", 64)}); err != nil {
			t.Fatal(err)
		}
		projectID = &id
	}
	store := runstore.NewPostgresStore(pool, storage)
	service := artifacts.NewService(storage.Repository(pool))
	var document documentFixture
	parameters := map[string]string{}
	if ref == contracts.ParameterToArtifact {
		parameters[workflow.Stages[workflow.EntryStage].Operation.Arguments["collected"].Name] = string(data["collected"].Data)
	}
	if fromRun {
		producer, err := catalog.ResolveRunWorkflow(ctx, contracts.DocumentMergeReview, nil)
		if err != nil {
			t.Fatal(err)
		}
		output := producer.Outputs["merged_document"]
		output.Primary = false
		if len(fixture) == 0 || !fixture[0].private {
			output.ProjectMaterial = new(true)
		}
		producer.Outputs["merged_document"] = output
		document = prepareDocument(t, service, store, producer, *projectID)
		if len(fixture) > 0 {
			*fixture[0] = document
		}
		parameters = map[string]string{"source_run": "producer", "source_output": document.output.Name, "source_revision": *document.output.Revision}
	}
	var limit *int64
	if workflow.TokenBudget != nil {
		limit = &workflow.TokenBudget.MaxTotalTokens
	}
	encoded, _ := json.Marshal(workflow)
	if _, err := runstoretest.CreateRun(ctx, store, runstore.CreateRunParams{MaxTotalTokens: limit, RunID: "transform-run", OwnerID: "owner", ProjectID: projectID, LaneClass: resolved.LaneClassTool, WorkflowName: workflow.Ref.Name, WorkflowVersion: workflow.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: encoded, Parameters: parameters, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()}); err != nil {
		t.Fatal(err)
	}
	scope, _ := artifacts.RunScope("transform-run")

	spec := workflow.Stages[workflow.EntryStage]
	pins := map[string]runstore.PinnedContextArtifact{}
	call := operations.Call{RunID: "transform-run", StageExecutionID: "transform-stage", ClaimID: "claim", Arguments: map[string]any{}, Inputs: map[string]contracts.ArtifactRef{}, Outputs: map[string]contracts.ArtifactRef{}}
	if ref == contracts.SelectAction || ref == contracts.ManifestCheck {
		for name, b := range spec.Operation.Arguments {
			call.Arguments[name] = b.Value
		}
	}
	if ref == contracts.SelectCheck {
		if !resolved.IsModelFreeStage(spec) || len(spec.Agents) != 0 {
			t.Fatal("unexpected Worker")
		}
		call.Arguments["strategy"] = spec.Operation.Arguments["strategy"].Value
	}
	if ref == contracts.ParameterToArtifact {
		call.Arguments["collected"] = parameters[spec.Operation.Arguments["collected"].Name]
	} else if fromRun {
		project, _ := artifacts.ProjectScope(*projectID)
		fork, err := service.Fork(ctx, artifacts.Fork{Source: project, SourceRef: document.head, Target: scope, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: "current"}, Kind: artifacts.LineageInputFork})
		if err != nil {
			t.Fatal(err)
		}
		call.Inputs["current"] = fork.TargetRef
		for k, v := range parameters {
			call.Arguments[k] = v
		}
		call.Arguments["base_input"] = ""
	} else if ref == contracts.MaterialSetMerge || ref == contracts.DocumentCompose && spec.Context.Artifacts["materials"].Required {
		if err := postgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
			svc := artifacts.NewService(storage.TxRepository(tx))
			proj, _ := artifacts.ProjectScope("transform-project")
			source := map[string]artifacts.Payload{"source": {MediaType: "text/plain", Data: []byte("body")}}
			slots := []string{"left", "right"}
			if ref == contracts.DocumentCompose {
				source = data
				slots = []string{"materials"}
			}
			set := contracts.MaterialSet{Schema: contracts.MaterialSetSchema}
			for name, body := range source {
				written, err := svc.Create(ctx, proj, contracts.ArtifactRef{Namespace: "docs", Name: name}, body)
				if err != nil {
					return err
				}
				m := contracts.ExactContent(written.Ref, written.MediaType, body.Data)
				member := contracts.MaterialDescriptor{ScopeKind: "project", ScopeID: "transform-project", Ref: m.Ref, Digest: m.Digest, MediaType: m.MediaType, SizeBytes: m.SizeBytes}
				set.Materials = append(set.Materials, member, member)
			}
			raw, err := json.Marshal(set)
			if err != nil {
				return err
			}
			var inputs []artifacts.MaterialInput
			for _, name := range slots {
				created, err := svc.Create(ctx, proj, contracts.ArtifactRef{Namespace: "docs", Name: name}, artifacts.Payload{MediaType: "application/json", Data: raw})
				if err != nil {
					return err
				}
				inputs = append(inputs, artifacts.MaterialInput{Name: name, Ref: created.Ref, Source: proj, Set: true, Required: true, MediaTypes: []string{"*/*"}})
			}
			checked, err := svc.CheckInputMaterials(ctx, artifacts.MaterialAuthority{OwnerID: "owner", ProjectID: "transform-project"}, inputs, &contracts.MaterialBudget{})
			if err != nil {
				return err
			}
			prepared, err := svc.MaterializeInputs(ctx, "transform-run", checked)
			if err != nil {
				return err
			}
			call.Inputs = prepared.Refs()
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	} else {
		for name, payload := range data {
			if (ref == contracts.ApplyActionResult || ref == contracts.ResolveObservations || ref == contracts.ComparePredictions || ref == contracts.RegistrySnapshot) && name == "selection" && projectID != nil {
				proj, _ := artifacts.ProjectScope(*projectID)
				source, err := service.Create(ctx, proj, contracts.ArtifactRef{Namespace: "research", Name: name}, payload)
				if err != nil {
					t.Fatal(err)
				}
				fork, err := service.Fork(ctx, artifacts.Fork{Source: proj, SourceRef: source.Ref, Target: scope, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: name}, Kind: artifacts.LineageInputFork})
				if err != nil {
					t.Fatal(err)
				}
				call.Inputs[name] = fork.TargetRef
				continue
			}
			written, err := service.Create(ctx, scope, contracts.ArtifactRef{Namespace: "inputs", Name: name}, payload)
			if err != nil {
				t.Fatal(err)
			}
			call.Inputs[name] = written.Ref
		}
	}
	for k, input := range spec.Context.Artifacts {
		pin := runstore.PinnedContextArtifact{Required: input.Required}
		if r, ok := call.Inputs[k]; ok {
			pin.Artifact = &r
		}
		pins[k] = pin
	}
	for k, out := range spec.Result.Artifacts {
		call.Outputs[k] = contracts.ArtifactRef{Namespace: out.From.Namespace, Name: out.From.Name}
	}
	if _, err := store.TransitionRun(ctx, "transform-run", runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.ClaimRunnableRun(ctx, "claim", time.Minute, nil, resolved.LaneClassTool); err != nil {
		t.Fatal(err)
	}
	if _, err := store.TransitionRun(ctx, "transform-run", runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "admitted"}); err != nil {
		t.Fatal(err)
	}
	stage, _ := json.Marshal(workflow.Stages[workflow.EntryStage])
	if _, err := store.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{PinOperationBalance: limit != nil, StageExecutionID: "transform-stage", RunID: "transform-run", StageName: workflow.EntryStage, Attempt: 1, LaneClass: resolved.LaneClassTool, StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: stage, StageContextSchemaVersion: contracts.APIVersion, StageContext: runstore.StageContextSnapshot{Parameters: parameters, Artifacts: pins}}); err != nil {
		t.Fatal(err)
	}
	if err := postgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		s := runstore.NewPostgresTxStore(tx, storage)
		if _, err := s.LockRunState(ctx, "transform-run", runstore.RunRunning); err != nil {
			return err
		}
		if _, err := s.LockStageState(ctx, "transform-run", "transform-stage", runstore.StagePreparing); err != nil {
			return err
		}
		if _, err := s.MarkStageAdmitted(ctx, "transform-stage"); err != nil {
			return err
		}
		_, err := s.StartStageOperation(ctx, "transform-run", "transform-stage", "claim")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if ref == contracts.SelectAction {
		stored, err := store.GetStageExecution(ctx, call.StageExecutionID)
		if err != nil {
			t.Fatal(err)
		}
		call.TokenBudget = stored.StageContext.TokenBudget
	}
	scoped, _ := service.Run("transform-run")

	registry, err := operations.NewRegistry(Modules(pool, storage, nil)...)
	if err != nil {
		t.Fatal(err)
	}
	if ref == contracts.ApplyActionResult {
		call = startSeedStage(t, registry, store, pool, storage, workflow, call)
	}
	return registry, call, store, scoped
}

func payload(mt, s string) artifacts.Payload {
	return artifacts.Payload{MediaType: mt, Data: []byte(s)}
}

func zipSource(t *testing.T, files map[string]string) artifacts.Payload {
	t.Helper()
	var b bytes.Buffer
	writer := zip.NewWriter(&b)
	for k, v := range files {
		f, err := writer.Create(k)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = f.Write([]byte(v)); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return payload("application/zip", b.String())
}

func TestSharedPostgresArtifactTransforms(t *testing.T) {
	var definitions map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &definitions); err != nil {
		t.Fatal(err)
	}
	var fixture struct {
		Base                map[string]string
		Left, Right, Merged string
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workspace-merged-state.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	src := zipSource(t, fixture.Base)
	md := payload("text/markdown", "A document.\n")
	jsonDoc := func(s string) artifacts.Payload { return payload("application/json", s) }
	materials := map[string]artifacts.Payload{"source": src, "dependency_report": md, "project_report": md}
	records := map[string]artifactops.Input{}
	for k, v := range materials {
		revision := "earlier"
		records[k] = artifactops.Input{Exact: contracts.ExactContent(contracts.ArtifactRef{Namespace: "inputs", Name: k, Revision: &revision}, v.MediaType, v.Data)}
	}
	manifest, err := artifactops.Manifest("earlier-run", records)
	if err != nil {
		t.Fatal(err)
	}
	materials["manifest"] = jsonDoc(string(manifest))
	var proposals []struct {
		Name     string
		Input    json.RawMessage
		Expected map[string][2]string
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "research-selection.json"), &proposals); err != nil || len(proposals) == 0 || proposals[0].Name != "glm_forecasts" || len(proposals[0].Expected) != 4 {
		t.Fatalf("missing Worker proposal: %v", err)
	}
	decision, err := artifactops.SelectResearch(proposals[0].Input, "adaptive")
	if err != nil {
		t.Fatal(err)
	}
	var selected struct{ Choice string }
	if err = json.Unmarshal(decision, &selected); err != nil {
		t.Fatal(err)
	}
	measurement := fmt.Sprintf(`{"schema":"contractor.research.measurement.v1","id":%q,"observed":0}`, selected.Choice)
	cases := map[string]map[string]artifacts.Payload{
		contracts.DocumentCompose:       {"chapter": {MediaType: "text/markdown", Data: []byte("Accepted")}, "other.md": {MediaType: "text/plain", Data: []byte("Excluded")}},
		contracts.ParameterToArtifact:   {"collected": jsonDoc(string(proposals[0].Input))},
		contracts.SelectAction:          nextInputs(t),
		contracts.ApplyActionResult:     seedInputs(t),
		contracts.ResolveObservations:   prepareInputs(t),
		contracts.RankCandidates:        frontierInputs(t),
		contracts.RecordObservation:     {"proposals": jsonDoc(string(proposals[0].Input)), "decision": jsonDoc(string(decision)), "measurement": jsonDoc(measurement)},
		contracts.SelectQuestion:        {"menu": jsonDoc(string(contractstest.ReadFile(t, "api", "testdata", "inquiry-menu.json")))},
		contracts.SelectCheck:           {"proposals": jsonDoc(string(proposals[0].Input))},
		contracts.OpenAPIDiff:           {"before": jsonDoc(`{"openapi":"3.1.0","paths":{}}`), "after": jsonDoc(`{"openapi":"3.1.0","paths":{"/sample":{"get":{}}}}`)},
		contracts.SourceDiff:            {"before": src, "after": zipSource(t, map[string]string{"readme": "two\n"})},
		contracts.ArtifactManifest:      {"source": src},
		contracts.ArtifactTextDiff:      {"before": md, "after": payload("text/plain", "replacement")},
		contracts.JSONMerge:             {"base": jsonDoc(`{"a":1,"b":2}`), "left": jsonDoc(`{"a":3,"b":2}`), "right": jsonDoc(`{"a":1,"b":4}`)},
		contracts.DocumentMergeReview:   {"base": md, "left": payload("text/markdown", "Header\nA document.\n"), "right": payload("text/markdown", "A document.\nEnd\n")},
		contracts.ArtifactArchive:       {"source": src, "report": md},
		contracts.MaterialSetMerge:      {},
		contracts.WorkspaceOverlayMerge: {"source": src, "left": payload(contracts.OverlayMediaType, fixture.Left), "right": payload(contracts.OverlayMediaType, fixture.Right)},
		contracts.ManifestCheck:         materials,
		contracts.DocumentValidate:      {"document": jsonDoc(`{"ok":true}`)},
	}
	cases[contracts.DocumentRebase] = nil
	cases[contracts.DocumentApply] = nil
	cases[contracts.RegistrySnapshot] = map[string]artifacts.Payload{"selection": jsonDoc(`{"schema":"contractor.research.registry-selection.v1","auditId":"absent","auditRevision":1,"fields":{"amount":"total"}}`)}
	binaryInputs := map[string]artifacts.Payload{}
	for _, key := range []string{"registry", "rules", "menu"} {
		binaryInputs[key] = jsonDoc(string(contractstest.ReadFile(t, "api", "testdata", "research-forecast", key+".json")))
	}
	predict := map[string]artifacts.Payload{}
	for _, name := range []string{"registry", "rules", "menu", "vocabulary"} {
		predict[name] = jsonDoc(string(contractstest.ReadFile(t, "api", "testdata", "research-table", name+".json")))
	}
	cases[contracts.EvaluateRules] = predict
	table, err := artifactops.PredictResearch(predict["registry"].Data, predict["vocabulary"].Data, predict["rules"].Data, predict["menu"].Data)
	if err != nil {
		t.Fatal(err)
	}
	cases[contracts.ComparePredictions] = map[string]artifacts.Payload{"tree": jsonDoc(string(table)), "selection": jsonDoc(fmt.Sprintf(`{"schema":"contractor.research.selection.v1","treeDigest":%q,"facts":[]}`, contentdigest.Bytes(table)))}
	shapes := contracts.ArtifactTransforms()
	if len(definitions) != len(cases) || len(shapes) != len(cases) {
		t.Fatal("missing operation cases")
	}
	verify := func(t *testing.T, ref, definition, strategy string) {
		t.Helper()
		registry, call, _, store := owned(t, ref, definition, cases[ref], ref != contracts.ArtifactTextDiff)
		first, err := registry.Run(t.Context(), ref, call)
		if ref == contracts.RegistrySnapshot {
			// The positive case runs in auditservice with a real admitted assertion.
			var failure *operations.Failure
			if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
				t.Fatalf("missing Audit: %v", err)
			}
			return
		}
		if err != nil {
			t.Fatal(err)
		}
		again, err := registry.Run(t.Context(), ref, call)
		if err != nil {
			t.Fatal(err)
		}
		for slot, mt := range shapes[ref].Outputs {
			r := first.Artifacts[slot]
			if !r.SameExact(again.Artifacts[slot]) {
				t.Fatal("replay changed result")
			}
			raw, err := store.Read(t.Context(), r)
			if err != nil || !slices.Contains(mt, raw.Payload.MediaType) || len(raw.Payload.Data) == 0 {
				t.Fatalf("%s %v", slot, err)
			}
			if ref == contracts.RankCandidates {
				var frontier struct {
					Kind    string
					Active  []string
					Classes int
				}
				if err := json.Unmarshal(raw.Payload.Data, &frontier); err != nil || frontier.Kind != "focus" || frontier.Classes != 3 || !slices.Equal(frontier.Active, []string{"member", "amount"}) {
					t.Fatalf("unexpected frontier: %s (%v)", raw.Payload.Data, err)
				}
			}
			if ref == contracts.SelectCheck {
				var decision struct{ Kind, Choice, Reason, Strategy string }
				want := proposals[0].Expected[strategy]
				if err := json.Unmarshal(raw.Payload.Data, &decision); err != nil || decision.Strategy != strategy || decision.Kind+" "+decision.Choice != want[0] || decision.Reason != want[1] {
					t.Fatalf("invalid decision: %s (%v)", raw.Payload.Data, err)
				}
			}
			if ref == contracts.JSONMerge && string(raw.Payload.Data) != "{\"a\":3,\"b\":4}\n" {
				t.Fatal("unexpected JSON merge bytes")
			}
			if ref == contracts.DocumentMergeReview && slot == "document" && (raw.Payload.MediaType != "text/markdown" || string(raw.Payload.Data) != "Header\nA document.\nEnd\n") {
				t.Fatal("wrong merged document")
			}
			if ref == contracts.WorkspaceOverlayMerge && string(raw.Payload.Data) != fixture.Merged {
				t.Fatal("incorrect merge")
			}
			if ref == contracts.DocumentCompose {
				text := string(raw.Payload.Data)
				if !strings.Contains(text, "docs/chapter") || strings.Count(text, "Accepted") != 1 || strings.Contains(text, "Excluded") {
					t.Fatal(text)
				}
			}
			if ref == contracts.MaterialSetMerge {
				set, err := contracts.DecodeMaterialSet(raw.Payload.Data)
				if err != nil || len(set.Materials) != 1 || set.Materials[0].ScopeKind != "project" || set.Materials[0].Ref.Name != "source" {
					t.Fatalf("bad original selection: %v %v", set, err)
				}
			}
		}
	}
	for ref := range cases {
		t.Run(ref, func(t *testing.T) {
			if ref == contracts.SelectCheck {
				for strategy := range proposals[0].Expected {
					t.Run(strategy, func(t *testing.T) {
						doc := strings.Replace(definitions[ref], "value: adaptive", "value: "+strategy, 1)
						verify(t, ref, doc, strategy)
					})
				}
				return
			}
			verify(t, ref, definitions[ref], "")
		})
	}
	t.Run("evaluate-rules/missing-required-vocabulary", func(t *testing.T) {
		// Valid binary rules would succeed if a missing pin could change modes.
		data := maps.Clone(binaryInputs)
		data["vocabulary"] = predict["vocabulary"]
		const ref = contracts.EvaluateRules
		registry, call, _, store := owned(t, ref, definitions[ref], data, true)
		delete(call.Inputs, "vocabulary")
		_, err := registry.Run(t.Context(), ref, call)
		var failure *operations.Failure
		if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
			t.Fatalf("missing typed input must fail permanently: %v", err)
		}
		if _, err := store.Metadata(t.Context(), call.Outputs["tree"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
			t.Fatalf("unexpected binary output: %v", err)
		}
	})
	t.Run("evaluate-rules/binary", func(t *testing.T) {
		cases[contracts.EvaluateRules] = binaryInputs
		verify(t, contracts.EvaluateRules, string(contractstest.ReadFile(t, "api", "testdata", "evaluate-rules-binary.yaml")), "")
	})
	for _, bad := range []string{"strategy", "media", "malformed", "large"} {
		t.Run("research-"+bad, func(t *testing.T) {
			ref := contracts.SelectCheck
			input := cases[ref]["proposals"]
			switch bad {
			case "media":
				input.MediaType = "text/plain"
			case "malformed":
				input = jsonDoc("{}")
			case "large":
				input = jsonDoc(string(input.Data) + strings.Repeat(" ", artifactops.MaxResearchBytes))
			}
			registry, c, _, store := owned(t, ref, definitions[ref], map[string]artifacts.Payload{"proposals": input}, true)
			if bad == "strategy" {
				c.Arguments["strategy"] = "falsification"
			}
			_, err := registry.Run(t.Context(), ref, c)
			var failure *operations.Failure
			if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
				t.Fatalf("wanted permanent rejection: %v", err)
			}
			if _, err := store.Metadata(t.Context(), c.Outputs["decision"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatalf("unexpected output: %v", err)
			}
		})
	}
	for _, reason := range []string{"media", "large", "malformed", "collision", "cancel", "claim", "foreign", "wrong-input"} {
		t.Run("observe-"+reason, func(t *testing.T) {
			ref := contracts.RecordObservation
			inputs := map[string]artifacts.Payload{}
			for k, v := range cases[ref] {
				inputs[k] = v
			}
			switch reason {
			case "media":
				inputs["measurement"] = payload("text/plain", measurement)
			case "large":
				inputs["measurement"] = jsonDoc(measurement + strings.Repeat(" ", artifactops.MaxResearchBytes))
			case "malformed":
				inputs["measurement"] = jsonDoc(`{"schema":"contractor.research.measurement.v1","id":"foreign","observed":0}`)
			}
			registry, c, runs, store := owned(t, ref, definitions[ref], inputs, true)
			ctx := t.Context()
			switch reason {
			case "collision":
				if _, err := store.Write(ctx, c.Outputs["proposals"], jsonDoc("{}"), nil); err != nil {
					t.Fatal(err)
				}
			case "claim":
				if err := runs.ReleaseRunClaim(ctx, c.RunID, c.ClaimID); err != nil {
					t.Fatal(err)
				}
			case "foreign":
				c.Outputs["proposals"] = contracts.ArtifactRef{Namespace: "other", Name: "target"}
			case "wrong-input":
				c.Inputs["decision"] = c.Inputs["proposals"]
			case "cancel":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			}
			if _, err := registry.Run(ctx, ref, c); err == nil {
				t.Fatal("accepted invalid observation")
			}
			if reason != "collision" {
				if _, err := store.Metadata(t.Context(), c.Outputs["proposals"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatalf("unexpected output: %v", err)
				}
			}
		})
	}
	for _, reason := range []string{"collision", "cancel", "claim", "foreign", "wrong-input"} {
		t.Run(reason, func(t *testing.T) {
			ref := contracts.OpenAPIDiff
			registry, c, runs, store := owned(t, ref, definitions[ref], cases[ref], true)
			ctx := t.Context()
			switch reason {
			case "collision":
				if _, err := store.Write(ctx, c.Outputs["report"], md, nil); err != nil {
					t.Fatal(err)
				}
			case "claim":
				if err := runs.ReleaseRunClaim(ctx, c.RunID, c.ClaimID); err != nil {
					t.Fatal(err)
				}
			case "foreign":
				c.Outputs["report"] = contracts.ArtifactRef{Namespace: "other", Name: "target"}
			case "wrong-input":
				c.Inputs["before"] = c.Inputs["after"]
			case "cancel":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			}
			if _, err := registry.Run(ctx, ref, c); err == nil {
				t.Fatal("accepted invalid request")
			}
			if _, err := store.Metadata(t.Context(), c.Outputs["diff"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatalf("partial output: %v", err)
			}
		})
	}
}

func TestSharedPostgresDocumentMerge(t *testing.T) {
	var definitions map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &definitions); err != nil {
		t.Fatal(err)
	}
	const ref = contracts.DocumentMergeReview
	like := func(s string) artifacts.Payload { return payload("text/vnd.likec4", s) }
	for _, tc := range []struct {
		name  string
		right artifacts.Payload
		code  string
	}{
		{"preserve type", like("a\nb\nC\n"), ""},
		{"conflict", like("sensitive-line\nb\nc\n"), "conflict"},
		{"mismatched type", payload("text/plain", "a\nb\nC\n"), "invalid_request"},
		{"binary", like("a\n\x00"), "invalid_request"},
		{"oversize", like(strings.Repeat("x", artifactops.MaxDocumentBytes+1)), "invalid_request"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			inputs := map[string]artifacts.Payload{"base": like("a\nb\nc\n"), "left": like("A\nb\nc\n"), "right": tc.right}
			registry, call, _, store := owned(t, ref, definitions[ref], inputs, true)
			result, err := registry.Run(t.Context(), ref, call)
			if tc.code == "" {
				if err != nil {
					t.Fatal(err)
				}
				out, err := store.Read(t.Context(), result.Artifacts["document"])
				if err != nil || out.Payload.MediaType != "text/vnd.likec4" || string(out.Payload.Data) != "A\nb\nC\n" {
					t.Fatalf("incorrect typed merge: %v", err)
				}
				return
			}
			var failure *operations.Failure
			if !errors.As(err, &failure) || failure.Code != tc.code || failure.Retryable || strings.Contains(failure.Message, "sensitive-line") {
				t.Fatalf("expected permanent %s, got %v", tc.code, err)
			}
			if _, err := store.Metadata(t.Context(), call.Outputs["document"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatalf("partial merge: %v", err)
			}
			report, err := store.Read(t.Context(), call.Outputs["report"])
			if tc.code == "conflict" {
				if err != nil || !bytes.Contains(report.Payload.Data, []byte(`"status":"conflict"`)) {
					t.Fatalf("missing conflict report: %v", err)
				}
			} else if !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatalf("invalid input published a report: %v", err)
			}
		})
	}
}

type documentFixture struct {
	private      bool
	project      artifacts.ScopedStore
	head, output contracts.ArtifactRef
}

func prepareDocument(t *testing.T, svc *artifacts.Service, runs *runstore.PostgresStore, workflow resolved.ResolvedWorkflow, projectID string) documentFixture {
	t.Helper()
	ctx := t.Context()
	p, _ := artifacts.ProjectScope(projectID)
	r, _ := artifacts.RunScope("producer")
	encoded, err := json.Marshal(workflow)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{RunID: r.ID(), OwnerID: "owner", ProjectID: &projectID, LaneClass: resolved.LaneClassTool, WorkflowName: workflow.Ref.Name, WorkflowVersion: workflow.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: encoded, Parameters: map[string]string{}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()}); err != nil {
		t.Fatal(err)
	}
	head, err := svc.Create(ctx, p, contracts.ArtifactRef{Namespace: "docs", Name: "guide"}, payload("text/plain", "old\n"))
	if err != nil {
		t.Fatal(err)
	}
	for name := range workflow.Inputs {
		if _, err := svc.Fork(ctx, artifacts.Fork{Source: p, SourceRef: head.Ref, Target: r, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: name}, Kind: artifacts.LineageInputFork}); err != nil {
			t.Fatal(err)
		}
	}
	doc, err := svc.Create(ctx, r, contracts.ArtifactRef{Namespace: "merge", Name: "document"}, payload("text/plain", "new\n"))
	if err != nil {
		t.Fatal(err)
	}
	output, err := svc.Fork(ctx, artifacts.Fork{Source: r, SourceRef: doc.Ref, Target: r, TargetRef: contracts.ArtifactRef{Namespace: "outputs", Name: "merged_document"}, Frozen: true, Kind: artifacts.LineageOutputBind})
	if err != nil {
		t.Fatal(err)
	}
	state := runstore.RunInitializing
	for _, next := range []runstore.WorkflowRunState{runstore.RunPending, runstore.RunRunning, runstore.RunSucceeded} {
		if _, err := runs.TransitionRun(ctx, r.ID(), state, next, runstore.Reason{Code: "test"}); err != nil {
			t.Fatal(err)
		}
		state = next
	}
	project, _ := svc.Project(projectID)
	return documentFixture{project: project, head: head.Ref, output: output.TargetRef}
}

func TestSharedDocumentApplyTransaction(t *testing.T) {
	var definitions map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &definitions); err != nil {
		t.Fatal(err)
	}
	const ref = contracts.DocumentApply
	for _, reason := range []string{"replay", "collision", "changed-arguments", "stale"} {
		t.Run(reason, func(t *testing.T) {
			ctx := t.Context()
			var f documentFixture
			registry, call, _, store := owned(t, ref, definitions[ref], nil, true, &f)
			target := contracts.ArtifactRef{Namespace: f.head.Namespace, Name: f.head.Name}
			expected := f.head
			advance := func(ref contracts.ArtifactRef) contracts.ArtifactRef {
				t.Helper()
				newer, err := f.project.Write(ctx, target, payload("text/plain", "later\n"), ref.Revision)
				if err != nil {
					t.Fatal(err)
				}
				return newer.Ref
			}
			switch reason {
			case "collision":
				if _, err := store.Write(ctx, call.Outputs["report"], payload("text/plain", "occupied"), nil); err != nil {
					t.Fatal(err)
				}
			case "changed-arguments":
				call.Arguments["source_run"] = "other"
			case "stale":
				expected = advance(f.head)
			}
			result, err := registry.Run(ctx, ref, call)
			if reason == "replay" {
				if err != nil {
					t.Fatal(err)
				}
				accepted, err := f.project.Read(ctx, target)
				if err != nil || string(accepted.Payload.Data) != "new\n" {
					t.Fatal("missing adopted body", err)
				}
				edges, err := f.project.ListLineage(ctx, accepted.Ref, artifacts.LineagePageQuery{Limit: 2})
				if err != nil || len(edges) != 1 || edges[0].Kind != artifacts.LineageProjectOutputPublish || !edges[0].Source.SameExact(f.output) || edges[0].SourceScopeID != "producer" {
					t.Fatalf("missing source edge %+v, %v", edges, err)
				}
				expected = advance(accepted.Ref)
				replay, err := registry.Run(ctx, ref, call)
				if err != nil || !result.Artifacts["report"].SameExact(replay.Artifacts["report"]) {
					t.Fatal("lost original result", err)
				}
			} else if err == nil {
				t.Fatal("unexpected success")
			}
			current, err := f.project.Metadata(ctx, target)
			if err != nil || !current.Ref.SameExact(expected) {
				t.Fatalf("overwrote the shared document on %s: %v", reason, err)
			}
		})
	}
}

func TestDocumentAncestorSelection(t *testing.T) {
	a, b := "first", "second"
	current := contracts.ArtifactRef{Namespace: "docs", Name: "guide", Revision: &b}
	older := current.Clone()
	older.Revision = &a
	edges := map[string]artifacts.LineageEdge{
		"base":    {SourceScope: artifacts.ScopeProject, SourceScopeID: "project", Source: older},
		"left":    {SourceScope: artifacts.ScopeProject, SourceScopeID: "project", Source: current},
		"foreign": {SourceScope: artifacts.ScopeProject, SourceScopeID: "elsewhere", Source: current},
	}
	for _, bad := range []string{"", "foreign", "unknown"} {
		if _, err := selectAncestor(edges, current, "project", bad); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
	if got, err := selectAncestor(edges, current, "project", "left"); err != nil || !got.SameExact(current) {
		t.Fatalf("lost explicit selection: %v", err)
	}
}

func frontierInputs(t *testing.T) map[string]artifacts.Payload {
	t.Helper()
	inputs := map[string]artifacts.Payload{}
	for _, name := range []string{"tree", "facts", "evidence"} {
		body := contractstest.ReadFile(t, "internal", "artifactops", "testdata", "frontier", name+".json")
		inputs[name] = payload("application/json", string(body))
	}
	return inputs
}

func TestSharedPostgresResearchFrontier(t *testing.T) {
	var definitions map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &definitions); err != nil {
		t.Fatal(err)
	}
	ref := contracts.RankCandidates
	for _, bad := range []string{"stale", "large", "media", "crossed", "claim", "cancel"} {
		t.Run(bad, func(t *testing.T) {
			inputs := frontierInputs(t)
			switch bad {
			case "stale":
				inputs["tree"] = payload("application/json", string(inputs["tree"].Data)+" ")
			case "large":
				inputs["facts"] = payload("application/json", string(inputs["facts"].Data)+strings.Repeat(" ", artifactops.MaxResearchBytes))
			case "media":
				inputs["evidence"] = payload("text/plain", string(inputs["evidence"].Data))
			case "crossed":
				inputs["facts"], inputs["evidence"] = inputs["evidence"], inputs["facts"]
			}
			registry, c, runs, store := owned(t, ref, definitions[ref], inputs, true)
			ctx := t.Context()
			switch bad {
			case "claim":
				if err := runs.ReleaseRunClaim(ctx, c.RunID, c.ClaimID); err != nil {
					t.Fatal(err)
				}
			case "cancel":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			}
			_, err := registry.Run(ctx, ref, c)
			if err == nil {
				t.Fatal("accepted invalid frontier")
			}
			if bad != "claim" && bad != "cancel" {
				var failure *operations.Failure
				if !errors.As(err, &failure) || failure.Code != "invalid_request" {
					t.Fatalf("unclassified failure %v", err)
				}
			}
			if _, err := store.Metadata(t.Context(), c.Outputs["frontier"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatalf("unexpected publication: %v", err)
			}
		})
	}
}

func prepareInputs(t *testing.T) map[string]artifacts.Payload {
	t.Helper()
	tree := frontierInputs(t)["tree"]
	selection := fmt.Sprintf(`{"schema":"contractor.research.selection.v1","treeDigest":%q,"facts":[]}`, contentdigest.Bytes(tree.Data))
	return map[string]artifacts.Payload{"tree": tree, "selection": payload("application/json", selection)}
}

func TestSharedPostgresResearchPrepareRefusesInvalidSelection(t *testing.T) {
	var docs map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &docs); err != nil {
		t.Fatal(err)
	}
	ref := contracts.ResolveObservations
	for _, kind := range []string{"projectless", "stale", "forged", "unknown", "null", "excess", "oversize", "collision"} {
		t.Run(kind, func(t *testing.T) {
			in := prepareInputs(t)
			s := string(in["selection"].Data)
			row := fmt.Sprintf(`{"receiptId":"missing","sourceDigest":%q}`, contentdigest.Bytes([]byte("x")))
			switch kind {
			case "stale":
				in["tree"] = payload("application/json", string(in["tree"].Data)+" ")
			case "forged":
				s = strings.Replace(s, "[]", `[{"observed":1}]`, 1)
			case "unknown":
				s = strings.Replace(s, "[]", "["+row+"]", 1)
			case "null":
				s = strings.TrimSuffix(s, "}") + `,"audit":null}`
			case "excess":
				s = strings.Replace(s, "[]", "["+strings.Repeat(row+",", artifactops.MaxTreeQuestions)+row+"]", 1)
			case "oversize":
				s += strings.Repeat(" ", artifactops.MaxResearchBytes)
			}
			in["selection"] = payload("application/json", s)
			registry, c, _, store := owned(t, ref, docs[ref], in, kind != "projectless")
			if kind == "collision" {
				if _, err := store.Write(t.Context(), c.Outputs["facts"], payload("application/json", "{}"), nil); err != nil {
					t.Fatal(err)
				}
			}
			_, err := registry.Run(t.Context(), ref, c)
			if err == nil {
				t.Fatal("accepted invalid selection")
			}
			if kind != "collision" {
				var failure *operations.Failure
				if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
					t.Fatalf("unexpected failure %v", err)
				}
			}
			for name, r := range c.Outputs {
				if kind == "collision" && name == "facts" {
					continue
				}
				if _, err := store.Read(t.Context(), r); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatalf("partial %s: %v", name, err)
				}
			}
		})
	}
}

func nextInputs(t *testing.T) map[string]artifacts.Payload {
	t.Helper()
	inputs := map[string]artifacts.Payload{}
	for name, file := range map[string]string{"source": "orders.json", "state": "state.json"} {
		raw, err := os.ReadFile(filepath.Join("../../config/testdata/workflow-call", file))
		if err != nil {
			t.Fatal(err)
		}
		inputs[name] = artifacts.Payload{MediaType: "application/json", Data: raw}
	}
	return inputs
}
func TestSharedPostgresResearchCoverage(t *testing.T) {
	read := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join("../../config/testdata/workflow-call", name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	doc := strings.NewReplacer("research-decision", "select-action", "maxTotalTokens: 768, verificationReserve: 48", "maxTotalTokens: 0, verificationReserve: 0",
		"research-propose@1", "order-read@1", "research-read@1", "order-copy@1",
		"          decision: {namespace: check, name: decision, required: true}\n          source: {namespace: inputs, name: source, required: true}\n          state: {repeat: state, required: true}",
		"          source: {namespace: check, name: decision, required: true}").Replace(string(read("research-decision.yaml")))
	for _, kind := range []string{"claim", "missing", "origin", "cancel", "replay"} {
		t.Run(kind, func(t *testing.T) {
			ctx := t.Context()
			state := read("editor-state.json")
			if kind == "origin" {
				state = bytes.Replace(state, []byte(`"group": "g0"`), []byte(`"group": "g1"`), 1)
			}
			inputs := map[string]artifacts.Payload{"source": {MediaType: "application/json", Data: read("editor.json")}, "state": {MediaType: "application/json", Data: state}}
			reg, c, runs, store := owned(t, contracts.SelectAction, doc, inputs, true)
			switch kind {
			case "claim":
				if err := runs.ReleaseRunClaim(ctx, c.RunID, c.ClaimID); err != nil {
					t.Fatal(err)
				}
			case "missing":
				delete(c.Inputs, "source")
			case "cancel":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			}
			first, err := reg.Run(ctx, contracts.SelectAction, c)
			if kind == "replay" {
				if err != nil {
					t.Fatal(err)
				}
				next, err := reg.Run(ctx, contracts.SelectAction, c)
				if err != nil || !first.Artifacts["decision"].SameExact(next.Artifacts["decision"]) {
					t.Fatal("decision replay", err)
				}
				return
			}
			if err == nil {
				t.Fatal("unexpected verdict")
			}
			if _, err := store.Read(t.Context(), c.Outputs["decision"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatalf("published: %v", err)
			}
		})
	}
}

func TestSharedPostgresResearchNext(t *testing.T) {
	raw, err := os.ReadFile("../../config/testdata/workflow-call/research-next.yaml")
	if err != nil {
		t.Fatal(err)
	}
	raw = bytes.Replace(raw, []byte("name: research-next,"), []byte("name: select-action,"), 1)
	for _, test := range []struct{ strategy, want string }{{"adaptive@1", "second"}, {"round-robin@1", "first"}} {
		t.Run(test.strategy, func(t *testing.T) {
			ctx := t.Context()
			manifest := strings.Replace(string(raw), "adaptive@1", test.strategy, 1)
			registry, call, runs, store := owned(t, contracts.SelectAction, manifest, nextInputs(t), true)
			changed := call
			b := *call.TokenBudget
			b.MaxTotalTokens = 100
			b.Available = 100
			b.AvailableForGeneration = 100
			changed.TokenBudget = &b
			if _, err := registry.Run(ctx, contracts.SelectAction, changed); err == nil {
				t.Fatal("accepted a forged balance")
			}
			missing := call
			missing.Inputs = map[string]contracts.ArtifactRef{"state": call.Inputs["state"]}
			if _, err := registry.Run(ctx, contracts.SelectAction, missing); err == nil {
				t.Fatal("ignored a missing required source")
			}
			var ref contracts.ArtifactRef
			for i := range 2 {
				result, err := registry.Run(ctx, contracts.SelectAction, call)
				if err != nil {
					t.Fatal(err)
				}
				if i != 0 && !ref.SameExact(result.Artifacts["decision"]) {
					t.Fatal("replayed with a new revision")
				}
				ref = result.Artifacts["decision"]
				data, err := store.Read(ctx, ref)
				if err != nil {
					t.Fatal(err)
				}
				var answer struct{ Action, Kind string }
				if err = json.Unmarshal(data.Payload.Data, &answer); err != nil || answer.Kind != "execute" || answer.Action != test.want {
					t.Fatalf("answer=%+v: %v", answer, err)
				}
			}
			if err := runs.ReleaseRunClaim(ctx, call.RunID, call.ClaimID); err != nil {
				t.Fatal(err)
			}
			if _, err := registry.Run(ctx, contracts.SelectAction, call); err == nil {
				t.Fatal("replayed after losing the claim")
			}
			if _, err := store.Read(ctx, ref); err != nil {
				t.Fatal("lost original decision", err)
			}
		})
	}
	for _, kind := range []string{"oversize", "missing-cell", "unknown-alias", "stale-source", "hidden", "max-menu", "tied", "empty-pool"} {
		t.Run(kind, func(t *testing.T) {
			ctx := t.Context()
			inputs := nextInputs(t)
			var state map[string]any
			if err := json.Unmarshal(inputs["state"].Data, &state); err != nil {
				t.Fatal(err)
			}
			row := state["menu"].([]any)[1].(map[string]any)
			table := state["table"].(map[string]any)
			check := table["checks"].([]any)[0].(map[string]any)
			want := ""
			switch kind {
			case "missing-cell":
				check["predictions"] = map[string]any{}
			case "unknown-alias":
				row["action"] = "unpublished"
			case "stale-source":
				inputs["source"] = payload("application/json", "{}")
			case "hidden":
				state["groundTruth"] = 1
			case "empty-pool":
				state["candidates"] = []any{}
				delete(state, "table")
				state["menu"] = state["menu"].([]any)[:1]
				want = "open_pool"
			case "tied":
				state["candidates"] = append(state["candidates"].([]any), map[string]any{"key": "B@1", "rule": "membership", "assumptions": "", "scope": "all", "producer": "another", "reserve": false})
				table["versions"] = append(table["versions"].([]any), map[string]any{"key": "B", "id": "other", "revision": 1})
				check["predictions"].(map[string]any)["B"] = map[string]any{"value": 1}
				want = "seek_alternative"
			case "max-menu":
				rows := []any{row}
				for i := range 63 {
					rows = append(rows, map[string]any{"action": "first", "target": fmt.Sprintf("q%d@1", i)})
				}
				state["menu"] = rows
				want = "challenge_leader"
			}
			b, err := json.Marshal(state)
			if err != nil {
				t.Fatal(err)
			}
			if kind == "oversize" {
				b = append(b, bytes.Repeat([]byte(" "), artifactops.MaxResearchStateBytes)...)
			}
			inputs["state"] = payload("application/json", string(b))
			registry, call, _, store := owned(t, contracts.SelectAction, string(raw), inputs, true)
			out, err := registry.Run(ctx, contracts.SelectAction, call)
			if want == "" {
				if err == nil {
					t.Fatal("accepted invalid request")
				}
				if _, err := store.Read(ctx, call.Outputs["decision"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatalf("decision after failure: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			data, err := store.Read(ctx, out.Artifacts["decision"])
			if err != nil {
				t.Fatal(err)
			}
			var d struct {
				Reason  string
				Ranking []json.RawMessage
			}
			if json.Unmarshal(data.Payload.Data, &d) != nil || d.Reason != want || kind == "max-menu" && len(d.Ranking) != 64 {
				t.Fatal(d.Reason, len(d.Ranking))
			}
		})
	}
}

func TestSharedDocumentApplyTransactionRejectsPrivateDocument(t *testing.T) {
	var definitions map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &definitions); err != nil {
		t.Fatal(err)
	}
	for _, ref := range []string{contracts.DocumentApply, contracts.DocumentRebase} {
		t.Run(ref, func(t *testing.T) {
			f := documentFixture{private: true}
			registry, call, _, store := owned(t, ref, definitions[ref], nil, true, &f)
			_, err := registry.Run(t.Context(), ref, call)
			var failure *operations.Failure
			if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
				t.Fatalf("expected permanent rejection: %v", err)
			}
			target := contracts.ArtifactRef{Namespace: f.head.Namespace, Name: f.head.Name}
			current, err := f.project.Metadata(t.Context(), target)
			if err != nil || !current.Ref.SameExact(f.head) {
				t.Fatalf("private document changed the target: %v", err)
			}
			for name, output := range call.Outputs {
				if _, err := store.Metadata(t.Context(), output); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatalf("unexpected %s: %v", name, err)
				}
			}
		})
	}
}

func TestSharedPostgresCheckedDocumentOutputs(t *testing.T) {
	var docs map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &docs); err != nil {
		t.Fatal(err)
	}
	for _, ref := range []string{contracts.DocumentValidate, contracts.ManifestCheck} {
		for _, reason := range []string{"claim", "cancel", "collision", "invalid", "large", "media", "wrong-input"} {
			t.Run(ref+"/"+reason, func(t *testing.T) {
				key := "document"
				data := map[string]artifacts.Payload{key: payload("application/yaml", "k: 1\n")}
				limit := artifactops.MaxDocumentBytes
				if ref == contracts.ManifestCheck {
					key = "manifest"
					limit = contracts.MaxMaterialDescriptorBytes
					entries := map[string]artifactops.Input{}
					data = map[string]artifacts.Payload{}
					for _, name := range []string{"source", "dependency_report", "project_report"} {
						data[name] = payload("text/plain", name)
						rev := "foreign"
						entries[name] = artifactops.Input{Exact: contracts.ExactContent(contracts.ArtifactRef{Namespace: "inputs", Name: name, Revision: &rev}, "text/plain", []byte(name))}
					}
					body, err := artifactops.Manifest("unrelated", entries)
					if err != nil {
						t.Fatal(err)
					}
					data[key] = payload("application/json", string(body))
				}
				switch reason {
				case "invalid":
					if ref == contracts.DocumentValidate {
						data[key] = payload("application/yaml", "PRIVATE: 1\nPRIVATE: 2")
					} else {
						data["source"] = payload("text/plain", "PRIVATE")
					}
				case "media":
					data[key] = payload("text/plain", string(data[key].Data))
				case "large":
					data[key] = payload(data[key].MediaType, string(data[key].Data)+strings.Repeat(" ", limit))
				}
				registry, c, runs, store := owned(t, ref, docs[ref], data, true)
				ctx := t.Context()
				target := c.Outputs["report"]
				switch reason {
				case "collision":
					if _, err := store.Write(ctx, target, payload("application/json", "{}"), nil); err != nil {
						t.Fatal(err)
					}
				case "claim":
					if err := runs.ReleaseRunClaim(ctx, c.RunID, c.ClaimID); err != nil {
						t.Fatal(err)
					}
				case "cancel":
					var cancel context.CancelFunc
					ctx, cancel = context.WithCancel(ctx)
					cancel()
				case "wrong-input":
					changed := c.Inputs[key]
					changed.Name = "different"
					c.Inputs[key] = changed
				}
				result, err := registry.Run(ctx, ref, c)
				if err == nil || len(result.Artifacts) != 0 || strings.Contains(err.Error(), "PRIVATE") {
					t.Fatalf("invalid check result: %v %v", result, err)
				}
				if reason == "invalid" || reason == "media" || reason == "large" {
					var failure *operations.Failure
					if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
						t.Fatalf("expected permanent invalid_request: %v", err)
					}
				}
				if reason == "collision" {
					prev, err := store.Read(t.Context(), target)
					if err != nil || string(prev.Payload.Data) != "{}" {
						t.Fatal("overwritten destination", err)
					}
				} else if _, err := store.Metadata(t.Context(), target); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatal("partial report", err)
				}
			})
		}
	}
}

func TestSharedPostgresStructuredDocumentEdits(t *testing.T) {
	var docs map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &docs); err != nil {
		t.Fatal(err)
	}
	const ref = contracts.JSONMerge
	obj := func(s string) artifacts.Payload { return payload("application/json", s) }
	for _, tc := range []struct {
		name  string
		right artifacts.Payload
		code  string
	}{
		{"arrays", obj(`{"SECRET":[1,4]}`), "conflict"},
		{"duplicate", obj(`{"SECRET":1,"SECRET":2}`), "invalid_request"},
		{"wrong type", payload("text/plain", "{}"), "invalid_request"},
		{"not object", obj("null"), "invalid_request"},
		{"over budget", obj("{}" + strings.Repeat(" ", artifactops.MaxDocumentBytes)), "invalid_request"},
		{"collision", obj(`{"SECRET":[1,2],"n":1}`), "conflict"},
		{"cancel", obj(`{"SECRET":[1,2],"n":1}`), ""},
		{"claim", obj(`{"SECRET":[1,2],"n":1}`), ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			inputs := map[string]artifacts.Payload{"base": obj(`{"SECRET":[1,2]}`), "left": obj(`{"SECRET":[3,2]}`), "right": tc.right}
			registry, call, runs, store := owned(t, ref, docs[ref], inputs, true)
			ctx := t.Context()
			target := call.Outputs["document"]
			switch tc.name {
			case "collision":
				if _, err := store.Write(ctx, target, obj("{}"), nil); err != nil {
					t.Fatal(err)
				}
			case "claim":
				if err := runs.ReleaseRunClaim(ctx, call.RunID, call.ClaimID); err != nil {
					t.Fatal(err)
				}
			case "cancel":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			}
			got, err := registry.Run(ctx, ref, call)
			if err == nil || len(got.Artifacts) != 0 || strings.Contains(err.Error(), "SECRET") {
				t.Fatal("unexpected result", got, err)
			}
			if tc.code != "" {
				var failure *operations.Failure
				if !errors.As(err, &failure) || failure.Code != tc.code || failure.Retryable {
					t.Fatalf("expected permanent %s, got %v", tc.code, err)
				}
			} else if tc.name == "cancel" && !errors.Is(err, context.Canceled) {
				t.Fatal(err)
			}
			if tc.name == "collision" {
				prev, err := store.Read(t.Context(), target)
				if err != nil || string(prev.Payload.Data) != "{}" {
					t.Fatal("overwritten destination", err)
				}
			} else if _, err := store.Metadata(t.Context(), target); !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatal("partial document", err)
			}
		})
	}
}

func TestSharedPostgresMaterialSelectionOperations(t *testing.T) {
	t.Run("named sections", func(t *testing.T) {
		const ref = contracts.DocumentCompose
		doc := string(contractstest.ReadFile(t, "api", "testdata", "compose-named.yaml"))
		registry, call, _, store := owned(t, ref, doc, map[string]artifacts.Payload{
			"second": payload("text/markdown", "Section B"),
			"first":  payload("text/markdown", "Section A"),
		}, true)
		result, err := registry.Run(t.Context(), ref, call)
		if err != nil {
			t.Fatal(err)
		}
		raw, err := store.Read(t.Context(), result.Artifacts["document"])
		text := string(raw.Payload.Data)
		if err != nil || !strings.Contains(text, "inputs/first") || !strings.Contains(text, "Section A") || strings.Index(text, "Section A") >= strings.Index(text, "Section B") {
			t.Fatalf("invalid named document: %v", err)
		}
		replay, err := registry.Run(t.Context(), ref, call)
		if err != nil || !replay.Artifacts["document"].SameExact(result.Artifacts["document"]) {
			t.Fatalf("replay changed result: %v", err)
		}
	})
	var docs map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &docs); err != nil {
		t.Fatal(err)
	}
	const ref = contracts.DocumentCompose
	t.Run("full batch keeps original citations and order", func(t *testing.T) {
		files := map[string]artifacts.Payload{}
		for i := range contracts.MaxSelectedMaterials {
			files[fmt.Sprintf("section-%02d", i)] = payload("text/markdown", fmt.Sprintf("Body %02d", i))
		}
		registry, call, _, store := owned(t, ref, docs[ref], files, true)
		result, err := registry.Run(t.Context(), ref, call)
		if err != nil {
			t.Fatal(err)
		}
		raw, err := store.Read(t.Context(), result.Artifacts["document"])
		if err != nil {
			t.Fatal(err)
		}
		text := string(raw.Payload.Data)
		for i := range contracts.MaxSelectedMaterials {
			citation := fmt.Sprintf("docs/section-%02d", i)
			body := fmt.Sprintf("Body %02d", i)
			if !strings.Contains(text, citation) || strings.Count(text, body) != 1 ||
				strings.Index(text, body) < strings.Index(text, citation) {
				t.Fatalf("missing or misplaced pair %s %s", citation, body)
			}
			_, text, _ = strings.Cut(text, body)
		}
	})
	for name, data := range map[string]map[string]artifacts.Payload{
		"zero-match": {"readme.md": {MediaType: "text/plain", Data: []byte("not-markdown")}},
		"invalid":    {"good": {MediaType: "text/markdown", Data: []byte("first")}, "bad": {MediaType: "text/markdown", Data: []byte{0xff}}},
		"cancel":     {"one": {MediaType: "text/markdown", Data: []byte("first")}},
	} {
		t.Run(name, func(t *testing.T) {
			registry, call, _, store := owned(t, ref, docs[ref], data, true)
			ctx := t.Context()
			if name == "cancel" {
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			}
			result, err := registry.Run(ctx, ref, call)
			if err == nil || len(result.Artifacts) != 0 {
				t.Fatal("unexpected output", result, err)
			}
			if name != "cancel" {
				var failure *operations.Failure
				if !errors.As(err, &failure) || failure.Retryable || failure.Code != "invalid_request" {
					t.Fatal(err)
				}
			}
			if _, err := store.Metadata(t.Context(), call.Outputs["document"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatalf("unexpected binding: %v", err)
			}
		})
	}
}

func TestSharedPostgresManifestPolicies(t *testing.T) {
	const ref = contracts.ManifestCheck
	definition := string(contractstest.ReadFile(t, "api", "testdata", "manifest-subset.yaml"))
	markdown := payload("text/markdown", "")
	files := map[string]artifacts.Payload{"source": zipSource(t, map[string]string{"note": "note"}), "dependency_report": markdown, "project_report": markdown}
	selection := map[string]artifactops.Input{}
	rev := "revision"
	for name, file := range files {
		selection[name] = artifactops.Input{Exact: contracts.ExactContent(contracts.ArtifactRef{Namespace: "inputs", Name: name, Revision: &rev}, file.MediaType, file.Data)}
	}
	selection["extra"] = selection["project_report"]
	raw, err := artifactops.Manifest("producer", selection)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, manifest, status string
		optional               bool
	}{
		{"required subset", string(raw), "matched", false},
		{"optional missing", "", "unverified", true},
		{"malformed optional", strings.Replace(string(raw), `,"sizeBytes":0`, "", 1), "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			workflow := definition
			if tc.optional {
				workflow = strings.Replace(workflow, "manifest:\n      required: true", "manifest:\n      required: false", 1)
				workflow = strings.Replace(workflow, "name: manifest, required: true", "name: manifest, required: false", 1)
			}
			inputs := maps.Clone(files)
			if tc.manifest != "" {
				inputs["manifest"] = payload("application/json", tc.manifest)
			}
			registry, call, _, store := owned(t, ref, workflow, inputs, true)
			result, err := registry.Run(t.Context(), ref, call)
			if tc.status == "" {
				var failure *operations.Failure
				if !errors.As(err, &failure) || failure.Code != "invalid_request" || failure.Retryable {
					t.Fatalf("expected permanent rejection: %v", err)
				}
				if _, err := store.Metadata(t.Context(), call.Outputs["report"]); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatalf("invalid check wrote a result: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			saved, err := store.Read(t.Context(), result.Artifacts["report"])
			var report struct {
				Status   string
				Compared map[string]contracts.ExactArtifact
			}
			if err != nil || json.Unmarshal(saved.Payload.Data, &report) != nil || report.Status != tc.status || len(report.Compared) != len(files) {
				t.Fatalf("unexpected report %s: %v", saved.Payload.Data, err)
			}
		})
	}
}
