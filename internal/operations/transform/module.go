// Package transform binds deterministic document transformations to ordinary
// exact Stage inputs, existing Run claims and atomic Artifact publication.
package transform

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"slices"

	"github.com/grauwolf32/contractor/internal/apierror"
	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/operations"
	postgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/scanplan"
	"github.com/grauwolf32/contractor/internal/stageresult"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type module struct {
	inputCipher runstore.InputCipher
	ref         string
	shape       contracts.TransformShape
	pool        *pgxpool.Pool
	storage     *artifactpostgres.Storage
}

func Modules(pool *pgxpool.Pool, storage *artifactpostgres.Storage, inputCipher runstore.InputCipher) []operations.Operation {
	var modules []operations.Operation
	for ref, shape := range contracts.ArtifactTransforms() {
		modules = append(modules, &module{inputCipher, ref, shape, pool, storage})
	}
	return modules
}

func (m *module) Ref() string { return m.ref }

func invalid() error {
	return &operations.Failure{Code: "invalid_request", Message: "Invalid artifact operation inputs, limits or bindings"}
}

func failure(err error) error {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, runstore.ErrConflict) {
		return err
	}
	if kind, ok := apierror.Of(err); ok {
		k := kind.ErrorKind()
		return &operations.Failure{Code: k.Code(), Message: k.Message(), Retryable: k.Retryable()}
	}
	return err
}

type stageTx struct {
	tx      pgx.Tx
	service *artifacts.Service
	runs    *runstore.PostgresStore
	owner   runstore.ProjectContext
	slots   map[string]resolved.ArtifactSlot
	spec    resolved.ResolvedStage
	name    string
}

// Both reading and writing check the persisted Stage and exact intent. Locks
// are released during domain work. All outputs commit together, in slot order.
func (m *module) fenced(ctx context.Context, c operations.Call, fn func(stageTx) error) error {
	return postgres.InTx(ctx, m.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		runs := runstore.NewPostgresTxStore(tx, m.storage)
		owner, err := runs.ProjectContext(ctx, c.RunID)
		if err == nil {
			if _, err = projectstore.NewPostgresStore(tx).LockActiveProject(ctx, owner.OwnerID, owner.ProjectID); err != nil {
				return err
			}
		} else if !errors.Is(err, runstore.ErrNotFound) {
			return err
		}
		stage, err := runs.LockStageOperation(ctx, c.RunID, c.StageExecutionID, c.ClaimID)
		if err != nil {
			return err
		}
		spec, err := resolved.DecodeResolvedStageSnapshot(stage.StageSpecSnapshot)
		if err != nil || stage.State != runstore.StageRunning || spec.Operation == nil || spec.Operation.Ref != m.ref || len(c.Arguments) != len(spec.Operation.Arguments) || len(c.Outputs) != len(spec.Result.Artifacts) {
			return invalid()
		}
		// The persisted Stage pins the strategy or the exact Run parameters
		// for document selection and private JSON input.
		for name, binding := range spec.Operation.Arguments {
			actual, ok := c.Arguments[name].(string)
			if !ok {
				return invalid()
			}
			if m.ref == contracts.OpenAPIDiff || m.ref == contracts.SelectAction || m.ref == contracts.ManifestCheck {
				if binding.Source != "literal" || binding.Value != actual {
					return invalid()
				}
				continue
			}
			if m.ref == contracts.SelectCheck {
				if binding.Source != "literal" || binding.Value != actual || !contracts.ValidResearchStrategy(actual) {
					return invalid()
				}
				continue
			}
			value, err := binding.ResolveParameter(stage.StageContext.Parameters)
			if err != nil || value != actual {
				return invalid()
			}
		}
		for k, slot := range spec.Result.Artifacts {
			dest := c.Outputs[k]
			if dest.Revision != nil || dest.Namespace != slot.From.Namespace || dest.Name != slot.From.Name {
				return invalid()
			}
		}
		selected := 0
		for k, slot := range spec.Context.Artifacts {
			pinned := stage.StageContext.Artifacts[k].Artifact
			if pinned == nil && !slot.Required {
				continue
			}
			if pinned == nil || !pinned.SameExact(c.Inputs[k]) || pinned.Namespace != slot.Namespace || pinned.Name != slot.Name {
				return invalid()
			}
			selected++
		}
		if selected != len(c.Inputs) {
			return invalid()
		}
		if (m.ref == contracts.SelectAction || m.ref == contracts.ApplyActionResult) && (stage.StageContext.TokenBudget == nil || c.TokenBudget == nil || *stage.StageContext.TokenBudget != *c.TokenBudget) {
			return invalid()
		}
		if err := fn(stageTx{tx, artifacts.NewService(m.storage.TxRepository(tx)), runs.PostgresStore, owner, spec.Result.Artifacts, spec, stage.StageName}); err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		_, err = runs.LockStageOperation(ctx, c.RunID, c.StageExecutionID, c.ClaimID)
		return err
	})
}

func (m *module) needsContent(slot string) bool {
	switch m.ref {
	case contracts.ArtifactManifest:
		return false
	case contracts.ManifestCheck:
		return slot == "manifest"
	default:
		return true
	}
}

func (m *module) Run(ctx context.Context, c operations.Call) (stageresult.StageContentResult, error) {
	empty := stageresult.StageContentResult{}
	ctx, release, err := m.storage.AcquireTransfer(ctx)
	if err != nil {
		return empty, failure(err)
	}
	defer release()
	if m.ref == contracts.DocumentApply {
		return m.applyDocument(ctx, c)
	}
	names := slices.Sorted(maps.Keys(c.Inputs))
	refs := make([]contracts.ArtifactRef, len(names))
	for i, k := range names {
		refs[i] = c.Inputs[k]
	}
	inputs := map[string]artifactops.Input{}
	var members []contracts.MaterialDescriptor
	var manifestPolicy artifactops.ManifestPolicy
	var format string
	var readings preparedReadings
	var witness artifactops.ResearchExecution
	var policy contracts.ResearchPolicy
	var choices map[string]contracts.ResearchAction
	var registry artifactops.ResearchRegistry
	err = m.fenced(ctx, c, func(t stageTx) error {
		service, runs, slots := t.service, t.runs, t.slots
		if m.ref == contracts.OpenAPIDiff && len(c.Arguments) != 0 {
			source, ok := c.Arguments["format_from"].(string)
			if !ok {
				return invalid()
			}
			var err error
			format, err = runs.WithInputCipher(m.inputCipher).InputForConsumer(ctx, c.RunID, c.StageExecutionID, source)
			if err != nil {
				return err
			}
			if format != "markdown" && format != "json" && format != "both" {
				return invalid()
			}
		}
		if m.ref == contracts.ManifestCheck {
			manifestPolicy = artifactops.ManifestPolicy{Subset: c.Arguments["mode"] == "subset", Optional: !t.spec.Context.Artifacts["manifest"].Required}
		}
		if m.ref == contracts.SelectAction {
			var policyErr error
			policy, policyErr = contracts.ParseResearchPolicy(t.spec.Operation.Arguments)
			if policyErr != nil {
				return invalid()
			}
			choices = researchChoices(t.spec)
			if policy.Evidence != "" {
				if err := t.coverageState(ctx, c); err != nil {
					return err
				}
			}
		}
		if m.ref == contracts.DocumentRebase {
			selected, err := t.selectDocument(ctx, c, false)
			if err != nil {
				return err
			}
			return selected.read(ctx, inputs)
		}
		_, set := t.spec.Context.Artifacts["materials"]
		if m.ref == contracts.MaterialSetMerge || m.ref == contracts.DocumentCompose && set {
			checked, err := checkedSets(ctx, service, runs, c)
			if err != nil {
				return err
			}
			if m.ref == contracts.DocumentCompose {
				selection := checked[c.Inputs["materials"].Name]
				return m.readMarkdownSet(ctx, t, c.RunID, inputs, selection)
			}
			members, err = mergeInputs(checked)
			return err
		}
		store, err := service.Run(c.RunID)
		if err != nil {
			return err
		}
		exact, err := store.DescribeExact(ctx, refs)
		if err != nil {
			return err
		}
		if m.ref == contracts.DocumentCompose {
			for i, item := range exact {
				inputs[names[i]] = artifactops.Input{Exact: item}
			}
			return m.readMarkdown(ctx, t, c.RunID, inputs, names, exact)
		}
		// Reject the whole selection before fetching even the first payload.
		var total int64
		for i, item := range exact {
			if !m.needsContent(names[i]) {
				continue
			}
			limit := int64(contracts.MaxArtifactPayloadBytes)
			switch m.ref {
			case contracts.SelectQuestion, contracts.SelectCheck, contracts.RecordObservation, contracts.RankCandidates, contracts.ResolveObservations, contracts.RegistrySnapshot, contracts.EvaluateRules, contracts.ComparePredictions, contracts.SelectAction, contracts.ApplyActionResult:
				limit = artifactops.MaxResearchBytes
				if names[i] == "state" {
					limit = artifactops.MaxResearchStateBytes
				}
				if item.MediaType != "application/json" {
					return invalid()
				}
			case contracts.DocumentMergeReview, contracts.JSONMerge:
				limit = artifactops.MaxDocumentBytes
				if item.MediaType != exact[0].MediaType || !slices.Contains(slots["document"].MediaTypes, item.MediaType) {
					return invalid()
				}
			case contracts.OpenAPIDiff:
				limit = scanplan.MaxSourceBytes
			case contracts.DocumentValidate:
				limit = artifactops.MaxDocumentBytes
			case contracts.ManifestCheck:
				limit = contracts.MaxMaterialDescriptorBytes
			case contracts.WorkspaceOverlayMerge:
				if names[i] != "source" {
					limit = artifactops.MaxOverlayBytes
				}
			}
			total += item.SizeBytes
			if item.SizeBytes > limit || total > 2*contracts.MaxArtifactPayloadBytes {
				return invalid()
			}
		}
		for i, item := range exact {
			in := artifactops.Input{Exact: item}
			if m.needsContent(names[i]) {
				read, err := store.ReadExact(ctx, item)
				if err != nil {
					return err
				}
				in.Data = read.Payload.Data
			}
			inputs[names[i]] = in
		}
		if m.ref == contracts.RegistrySnapshot {
			registry, err = m.registryView(ctx, t, c, inputs["selection"].Data)
			return err
		}
		if m.ref == contracts.ApplyActionResult {
			witness, err = t.researchExecution(ctx, c)
			if err != nil || c.Inputs["selection"].Revision == nil {
				return err
			}
		}
		if _, review := inputs["state"]; m.ref == contracts.ComparePredictions && review {
			return nil
		}
		if m.ref == contracts.ResolveObservations || m.ref == contracts.ComparePredictions || m.ref == contracts.ApplyActionResult {
			readings, err = m.selectedReadings(ctx, t, c, inputs)
			return err
		}
		return nil
	})
	if err != nil {
		return empty, failure(err)
	}
	var outputs map[string][]byte
	var conflict *artifactops.DocumentConflict
	if m.ref == contracts.ParameterToArtifact {
		raw, _ := c.Arguments[contracts.ParameterArtifactArgument].(string)
		var data []byte
		data, err = artifactops.ParameterJSON(raw)
		outputs = map[string][]byte{contracts.ParameterArtifactArgument: data}
	} else if m.ref == contracts.ManifestCheck {
		var report []byte
		report, err = artifactops.CheckManifest(inputs, manifestPolicy)
		outputs = map[string][]byte{"report": report}
	} else if m.ref == contracts.SelectAction {
		var decision []byte
		decision, err = artifactops.NextResearch(inputs["state"], inputs["source"], policy, choices, *c.TokenBudget)
		outputs = map[string][]byte{"decision": decision}
	} else if m.ref == contracts.ApplyActionResult {
		var data []byte
		if _, ok := inputs["selection"]; ok {
			data, err = artifactops.SeedResearch(inputs, readings.facts, readings.evidence)
		} else {
			data, err = artifactops.UpdateResearch(inputs, witness)
		}
		outputs = map[string][]byte{"state": data}
	} else if m.ref == contracts.SelectQuestion {
		var decision []byte
		decision, err = artifactops.SelectQuestion(inputs["menu"].Data)
		outputs = map[string][]byte{"decision": decision}
	} else if m.ref == contracts.SelectCheck {
		strategy, _ := c.Arguments["strategy"].(string)
		var decision []byte
		decision, err = artifactops.SelectResearch(inputs["proposals"].Data, strategy)
		outputs = map[string][]byte{"decision": decision}
	} else if m.ref == contracts.RegistrySnapshot {
		var data []byte
		data, err = registry.Encode()
		outputs = map[string][]byte{"registry": data}
	} else if m.ref == contracts.EvaluateRules {
		var data []byte
		if vocabulary, typed := inputs["vocabulary"]; typed {
			data, err = artifactops.PredictResearch(inputs["registry"].Data, vocabulary.Data, inputs["rules"].Data, inputs["menu"].Data)
		} else {
			data, err = artifactops.ForecastResearch(inputs["registry"].Data, inputs["rules"].Data, inputs["menu"].Data)
		}
		outputs = map[string][]byte{"tree": data}
	} else if m.ref == contracts.ComparePredictions {
		var data []byte
		if state, ok := inputs["state"]; ok {
			data, err = artifactops.ReviewEvidence(state)
		} else {
			data, err = artifactops.CompareResearch(inputs["tree"].Data, readings.facts, readings.evidence)
		}
		outputs = map[string][]byte{"comparison": data}
	} else if m.ref == contracts.ResolveObservations {
		outputs, err = artifactops.PrepareResearch(inputs["tree"].Data, readings.facts, readings.evidence)
	} else if m.ref == contracts.RankCandidates {
		var frontier []byte
		frontier, err = artifactops.ResearchFrontier(inputs["tree"].Data, inputs["facts"].Data, inputs["evidence"].Data)
		outputs = map[string][]byte{"frontier": frontier}
	} else if m.ref == contracts.RecordObservation {
		var next []byte
		next, err = artifactops.ObserveResearch(inputs["proposals"].Data, inputs["decision"].Data, inputs["measurement"].Data)
		outputs = map[string][]byte{"proposals": next}
	} else if m.ref == contracts.DocumentMergeReview || m.ref == contracts.DocumentRebase {
		source, _ := c.Arguments["source_run"].(string)
		var data, report []byte
		data, report, err = artifactops.ReviewDocument(ctx, inputs["base"], inputs["left"], inputs["right"], source)
		if errors.As(err, &conflict) {
			// A conflict commits only its diagnostic, never a partial document.
			outputs = map[string][]byte{"report": report}
			err = nil
		} else {
			outputs = map[string][]byte{"document": data, "report": report}
		}
	} else {
		outputs, err = m.compute(ctx, c.RunID, inputs, members)
	}
	if err != nil {
		if ctx.Err() != nil {
			return empty, ctx.Err()
		}
		if errors.Is(err, artifactops.ErrJSONMergeConflict) {
			return empty, &operations.Failure{Code: apierror.Conflict.Code(), Message: artifactops.ErrJSONMergeConflict.Error()}
		}
		if errors.Is(err, artifactops.ErrOverlayConflict) {
			return empty, &operations.Failure{Code: "invalid_request", Message: "Workspace overlays contain conflicting changes"}
		}
		if m.ref == contracts.DocumentValidate {
			return empty, &operations.Failure{Code: "invalid_request", Message: "The document is not valid bounded JSON or YAML"}
		}
		if m.ref == contracts.ManifestCheck {
			return empty, &operations.Failure{Code: "invalid_request", Message: "The manifest is invalid or does not match the selected files"}
		}
		return empty, invalid()
	}
	if err := ctx.Err(); err != nil {
		return empty, err
	}
	limit := contracts.MaxArtifactPayloadBytes
	if m.ref == contracts.ManifestCheck || m.ref == contracts.DocumentValidate {
		limit = contracts.MaxMaterialDescriptorBytes
	}
	digests := map[string]string{}
	for name, data := range outputs {
		if len(data) > limit || len(m.shape.Outputs[name]) == 0 {
			return empty, invalid()
		}
		digests[name] = contentdigest.Bytes(data)
	}
	if conflict == nil && len(outputs) != len(m.shape.Outputs) {
		return empty, invalid()
	}
	// Render only after the owner has answered. Publish the selected formats
	// through the existing atomic, exact-output path, with no answer artifact.
	switch format {
	case "markdown":
		delete(outputs, "diff")
	case "json":
		delete(outputs, "report")
	}
	result := map[string]contracts.ArtifactRef{}
	err = m.fenced(ctx, c, func(t stageTx) error {
		service := t.service
		if m.ref == contracts.DocumentRebase {
			if _, err := t.selectDocument(ctx, c, false); err != nil {
				return err
			}
		}
		store, err := service.Run(c.RunID)
		if err != nil {
			return err
		}
		if _, err := store.DescribeExact(ctx, refs); err != nil {
			return err
		}
		scope, err := artifacts.RunScope(c.RunID)
		if err != nil {
			return err
		}
		for _, name := range slices.Sorted(maps.Keys(outputs)) {
			dest := c.Outputs[name]
			data := outputs[name]
			media := m.shape.Outputs[name][0]
			if name == "document" && len(m.shape.Outputs[name]) > 1 {
				media = inputs["base"].Exact.MediaType
			}
			prior, err := store.Metadata(ctx, dest)
			if err == nil {
				if prior.Digest != digests[name] || prior.Size != int64(len(data)) || prior.MediaType != media {
					return artifacts.ErrArtifactConflict
				}
				if _, err := store.ReadExact(ctx, prior.Exact()); err != nil {
					return err
				}
				result[name] = prior.Ref
				continue
			}
			if !errors.Is(err, artifacts.ErrArtifactNotFound) {
				return err
			}
			created, err := service.Create(ctx, scope, dest, artifacts.Payload{MediaType: media, Data: data})
			if err != nil {
				return err
			}
			result[name] = created.Ref
		}
		return nil
	})
	if err != nil {
		if (m.ref == contracts.DocumentMergeReview || m.ref == contracts.DocumentRebase) && errors.Is(err, artifacts.ErrArtifactConflict) {
			return empty, invalid()
		}
		return empty, failure(err)
	}
	if conflict != nil {
		return empty, &operations.Failure{Code: apierror.Conflict.Code(), Message: conflict.Error()}
	}
	return stageresult.StageContentResult{APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "Published the selected artifact transformation.", Artifacts: result}, nil
}

// The caller has checked the exact metadata and aggregate size. Read all
// pinned revisions in order and verify each payload against the same pin.
func readVerifiedBatch(ctx context.Context, repo *artifactpostgres.Repository, scope artifacts.Scope, pins []contracts.ExactArtifact) ([][]byte, error) {
	requests := make([]artifactpostgres.ExactReadRequest, len(pins))
	for i, pin := range pins {
		requests[i] = artifactpostgres.ExactReadRequest{Scope: scope, Ref: pin.Ref}
	}
	reads, err := repo.ReadExactBatch(ctx, requests)
	if err != nil {
		return nil, err
	}
	out := make([][]byte, len(reads))
	for i, r := range reads {
		if pins[i].Verify(r.Exact()) != nil {
			return nil, invalid()
		}
		out[i] = r.Payload.Data
	}
	return out, nil
}

// Reuse the materializer's verified mapping back to the original selections.
// A local view's nested JSON never becomes permission to read foreign bytes.
func checkedSets(ctx context.Context, service *artifacts.Service, runs *runstore.PostgresStore, c operations.Call) (map[string]artifacts.InputMapping, error) {
	run, err := runs.GetRun(ctx, c.RunID)
	if err != nil {
		return nil, err
	}
	workflow, err := resolved.DecodeResolvedWorkflowSnapshot(run.WorkflowSnapshot)
	if err != nil {
		return nil, invalid()
	}
	authority := artifacts.MaterialAuthority{OwnerID: run.OwnerID}
	if run.ProjectID != nil {
		authority.ProjectID = *run.ProjectID
	}
	specs := []artifacts.MaterialInput{}
	for _, ref := range c.Inputs {
		slot := workflow.Inputs[ref.Name]
		if !slot.MaterialSet {
			return nil, invalid()
		}
		specs = append(specs, artifacts.MaterialInput{Name: ref.Name, Ref: ref, Set: true, Required: true, MediaTypes: slot.MediaTypes})
	}
	return service.DescribeInputMaterials(ctx, c.RunID, authority, specs)
}
func mergeInputs(checked map[string]artifacts.InputMapping) ([]contracts.MaterialDescriptor, error) {
	budget := contracts.MaterialBudget{}
	for _, selection := range checked {
		for _, member := range selection.Members {
			if err := budget.Add(member); err != nil {
				return nil, invalid()
			}
		}
	}
	return budget.Materials(), nil
}

func (m *module) compute(ctx context.Context, id string, in map[string]artifactops.Input, members []contracts.MaterialDescriptor) (map[string][]byte, error) {
	a, b := in["before"], in["after"]
	out := map[string][]byte{}
	var err error
	switch m.ref {
	case contracts.OpenAPIDiff:
		out["diff"], out["report"], err = auditdomain.CompareOpenAPI(ctx, a.Data, a.Exact.MediaType, b.Data, b.Exact.MediaType)
	case contracts.SourceDiff:
		out["diff"], out["patch"], err = artifactops.SourceDiff(ctx, a, b)
	case contracts.ArtifactManifest:
		out["manifest"], err = artifactops.Manifest(id, in)
	case contracts.ArtifactTextDiff:
		out["patch"], err = artifactops.TextDiff(in)
	case contracts.JSONMerge:
		out["document"], err = artifactops.MergeJSON(ctx, in["base"], in["left"], in["right"])
	case contracts.DocumentCompose:
		out["document"], err = artifactops.Compose(in)
	case contracts.DocumentValidate:
		out["report"], err = artifactops.ValidateStructuredDocument(ctx, in["document"])
	case contracts.ArtifactArchive:
		out["archive"], err = artifactops.Archive(ctx, id, in)
	case contracts.WorkspaceOverlayMerge:
		out["state"], err = artifactops.MergeOverlay(ctx, in)
	case contracts.MaterialSetMerge:
		out["materials"], err = json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: members})
		if len(out["materials"]) > contracts.MaxMaterialDescriptorBytes {
			return nil, invalid()
		}
	default:
		return nil, invalid()
	}
	return out, err
}
