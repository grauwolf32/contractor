package runservice

import (
	"context"
	"errors"
	"fmt"
	"sort"

	"github.com/grauwolf32/contractor/internal/agentskills"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/engagementcontract"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/contracts/scan"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/engagement"
	"github.com/grauwolf32/contractor/internal/helpers/clone"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

// CreatePublic preserves the public create/replay contract while keeping all
// mutable resolution behind a replay-first boundary. A committed response-loss
// replay therefore does not need the original Workflow credential, Runtime
// label binding, Skill binding, or Project target to remain current.
func (s *Service) CreatePublic(ctx context.Context, params PublicCreateParams) (CreateResult, error) {
	if params.ExpectedModelSelectionDigest != "" && (params.ProjectID == nil || params.PinnedWorkflow != nil || !contentdigest.Valid(params.ExpectedModelSelectionDigest)) {
		return CreateResult{}, ErrInvalid
	}
	normalized, err := normalizePublicCreate(params)
	if err != nil {
		return CreateResult{}, err
	}
	stored, replayed, err := s.runs.LookupRunIdempotency(
		ctx, normalized.OwnerID, normalized.IdempotencyKey, normalized.RequestDigest,
	)
	if err != nil {
		return CreateResult{}, err
	}
	if replayed {
		return CreateResult{Run: stored, Replayed: true}, nil
	}
	runID, err := normalized.NewRunID()
	if err != nil {
		return CreateResult{}, fmt.Errorf("generate WorkflowRun identity: %w", err)
	}

	created := false
	createPinned := func() error {
		return s.credentialGuard.WithRunCreation(ctx, func() error {
			var project projectstore.Project
			var pin settingsstore.ModelSelectionPin
			if normalized.ProjectID != nil {
				var err error
				project, err = s.projects.Get(ctx, normalized.OwnerID, *normalized.ProjectID)
				if err != nil {
					return err
				}
				if project.Lifecycle == projectstore.LifecycleDeleting {
					return projectstore.ErrDeleting
				}
			}
			var workflow resolved.ResolvedWorkflow
			var resolveErr error
			if normalized.PinnedWorkflow != nil {
				workflow, resolveErr = s.workflows.ResolvePinnedRunWorkflow(ctx, *normalized.PinnedWorkflow, s.llmCredentials)
			} else {
				workflow, pin, resolveErr = s.workflows.ResolveProjectRunWorkflow(ctx, normalized.Workflow, s.llmCredentials, project.ModelID)
				if pin.CatalogDigest != "" {
					pin.ProjectRevision = project.Revision
				}
			}
			if errors.Is(resolveErr, settingsstore.ErrModelSelectionInvalid) {
				if normalized.ExpectedModelSelectionDigest != "" {
					return settingsstore.ErrPrecondition
				}
				return resolveErr
			}
			if resolveErr != nil {
				// A credential lookup outage keeps its cause so the caller can
				// answer the retryable recovery or storage outcome.
				if errors.Is(resolveErr, settingsstore.ErrModelSelectionRead) || errors.Is(resolveErr, resolved.ErrCredentialLookup) || errors.Is(resolveErr, contentdigest.ErrPinnedSelectionChanged) {
					return resolveErr
				}
				return fmt.Errorf("%w: invalid Workflow selection: %v", ErrInvalid, resolveErr)
			}
			if expected := normalized.ExpectedModelSelectionDigest; expected != "" {
				digest, err := pin.ReviewDigest(project.ProjectID, "workflow", normalized.Workflow, workflow)
				if err != nil {
					return err
				}
				if expected != digest {
					return settingsstore.ErrPrecondition
				}
			}
			if err := contentdigest.CheckPinnedSelection(normalized.ExpectedWorkflowSHA256, workflow); err != nil {
				return err
			}
			if workflow.Stages[workflow.EntryStage].CanCheckpoint() {
				if normalized.PinnedWorkflow != nil || normalized.ExpectedWorkflowSHA256 != "" || normalized.FindingCheck != nil {
					return fmt.Errorf("%w: Worker checkpoints require an ordinary Run", ErrInvalid)
				}
				if !s.workerQuestionsAvailable {
					return fmt.Errorf("%w: Worker checkpoints are unavailable", ErrNotConfigured)
				}
			}
			target, validationErr := findingCompletionTarget(workflow, normalized)
			if validationErr != nil {
				return validationErr
			}
			if target == nil {
				if err := validateSelectedInputs(workflow, normalized.Parameters, normalized.Inputs, normalized.MaterialSets); err != nil {
					return err
				}
			}
			engagementSlot, slotErr := engagement.InputSlot(workflow.Inputs)
			if slotErr != nil {
				return fmt.Errorf("%w: engagement input declaration is invalid", ErrInvalid)
			}
			_, hasEngagement := normalized.Inputs[engagementSlot]
			skillRefs, resolveErr := resolved.WorkflowSkillRefs(workflow)
			if resolveErr != nil {
				return fmt.Errorf("%w: invalid Workflow Skill selection: %v", ErrInvalid, resolveErr)
			}
			if len(skillRefs) > 0 && !s.skillInitializationAvailable {
				return fmt.Errorf("%w: Run Skill initialization is unavailable", ErrNotConfigured)
			}
			// The stored snapshot is the bounded encoding the Scheduler
			// measures again; an oversized one is rejected before acceptance
			// (CAT-R76).
			workflowSnapshot, encodeErr := resolved.EncodeResolvedWorkflowSnapshot(workflow)
			if errors.Is(encodeErr, resolved.ErrWorkflowSnapshotTooLarge) {
				return fmt.Errorf("%w: %v", ErrInvalid, encodeErr)
			}
			if encodeErr != nil {
				return encodeErr
			}

			var projectTarget *runtimesettings.HTTPOriginTargetRef
			if normalized.ProjectID != nil {
				if !hasEngagement && (normalized.FindingCheck == nil || normalized.FindingCheck.Source == nil) {
					projectTarget = project.HTTPTarget.Clone()
				}
				if projectTarget != nil && projectTarget.Credential != nil {
					// The target was authorized when it was attached; pinning it
					// re-checks that the requesting owner may still use it.
					if credentialErr := s.runtimeCredentials.ValidateRuntimeCredentialUse(
						ctx, credentials.RuntimeCredentialUser{
							UserID: normalized.OwnerID, Operations: normalized.OperationsPrincipal,
						},
						projectTarget.Credential.CredentialID, string(projectTarget.Credential.Kind),
					); credentialErr != nil {
						return credentialErr
					}
				}
			}
			parameters := clone.Map(normalized.Parameters)
			if target != nil {
				if normalized.FindingCheck.Source == nil {
					if projectTarget == nil {
						return fmt.Errorf("%w: Finding HTTP validation requires a Project target", ErrInvalid)
					}
					parameters["target"] = projectTarget.URL
				}
				inputs := contracts.CloneArtifactRefs(normalized.Inputs)
				slots := []string{target.ContextSlot, "finding"}
				if normalized.FindingCheck.Baseline != nil {
					slots = append(slots, "baseline")
				}
				if normalized.FindingCheck.Source != nil {
					slots = append(slots, "source")
				}
				for _, slot := range slots {
					inputs[slot] = contracts.ArtifactRef{Namespace: "inputs", Name: slot}
				}
				if err := validateWorkflowInputs(workflow, parameters, inputs); err != nil {
					return err
				}
			}

			return s.publicTransaction(ctx, func(runs PublicRunWriter, artifactService *artifacts.Service, credentialValidator RuntimeCredentialValidator) error {
				// The PostgreSQL unit of work may replay this entire database-only
				// callback with a fresh snapshot after a definite transaction abort.
				stored, created, err = runstore.WorkflowRun{}, false, nil
				if err := runs.CheckModelSelection(ctx, normalized.OwnerID, normalized.ProjectID, pin); err != nil {
					return err
				}
				catalog, catalogErr := agentskills.NewCatalog(artifactService)
				if catalogErr != nil {
					return catalogErr
				}
				runtimeSnapshot, pinErr := runs.PinRuntimeLabels(ctx, normalized.RuntimeLabels, resolved.WorkflowRuntimeRequirements(workflow))
				if pinErr != nil {
					return pinErr
				}
				if err := contentdigest.CheckPinnedSelection(normalized.ExpectedRuntimeSHA256, runtimeSnapshot); err != nil {
					return err
				}
				selectedSkills := []agentskills.RunSkillSnapshot{}
				if len(skillRefs) > 0 {
					selectedSkills, catalogErr = catalog.SelectRunSources(ctx, normalized.OwnerID, skillRefs)
					if catalogErr != nil {
						return catalogErr
					}
					if catalogErr = agentskills.ValidateSelectedLimits(
						selectedSkills, resolved.WorkflowSkillSets(workflow),
					); catalogErr != nil {
						return catalogErr
					}
				}
				if err := contentdigest.CheckPinnedSelection(normalized.ExpectedSkillsSHA256, selectedSkills); err != nil {
					return err
				}
				policy, policyErr := selectRunEngagement(ctx, artifactService, credentialValidator, workflow, normalized, engagementSlot)
				if policyErr != nil {
					return policyErr
				}
				credentialIDs := []string{}
				if policy != nil {
					credentialIDs = engagement.CredentialIDs(policy.Document)
				}
				var tokenLimit *int64
				var reserve int64
				if b := workflow.TokenBudget; b != nil {
					tokenLimit = &b.MaxTotalTokens
					reserve = b.VerificationReserve
				}
				stored, created, err = runs.CreateRunIdempotent(ctx, runstore.CreateRunIdempotentParams{
					CreateRunParams: runstore.CreateRunParams{
						MaxTotalTokens: tokenLimit, VerificationReserve: reserve,
						RequiredPlacementLabels: append([]string{}, normalized.requiredPlacementLabels...),
						RunID:                   runID, OwnerID: normalized.OwnerID, ProjectID: normalized.ProjectID,
						WorkflowName: workflow.Ref.Name, WorkflowVersion: workflow.Ref.Version,
						WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: workflowSnapshot,
						Parameters: clone.Map(parameters), MetadataLabels: normalized.MetadataLabels,
						RuntimeConfig: runtimeSnapshot, ProjectHTTPTarget: projectTarget,
						EngagementCredentialIDs: credentialIDs,
						LaneClass:               resolved.EntryLaneClass(workflow),
					},
					IdempotencyKey: normalized.IdempotencyKey, RequestDigest: normalized.RequestDigest,
				})
				if err != nil || !created {
					return err
				}
				if len(selectedSkills) > 0 {
					if err := runs.SetRunSkillSelections(ctx, runID, selectedSkills); err != nil {
						return err
					}
					if err := catalog.RequireRunSources(ctx, normalized.OwnerID, selectedSkills); err != nil {
						return err
					}
				}
				projectID := ""
				if normalized.ProjectID != nil {
					projectID = *normalized.ProjectID
				}
				var budget *contracts.MaterialBudget
				if workflowHasMaterialSets(workflow) {
					budget = &contracts.MaterialBudget{}
				}
				inputs := clone.Map(normalized.Inputs)
				expected := map[string]contracts.ExactArtifact{}
				excluded := map[string]bool{}
				if policy != nil {
					inputs[engagementSlot] = policy.Artifact.Ref
					expected[engagementSlot] = policy.Artifact
					excluded[engagementSlot] = true
				}
				checked, err := checkWorkflowInputs(ctx, artifactService, workflow, inputs, artifacts.MaterialAuthority{OwnerID: normalized.OwnerID, ProjectID: projectID}, func(slot string) (artifacts.Scope, error) {
					return inputSourceScope(normalized.OwnerID, normalized.ProjectID, workflow.Inputs[slot].SourceScope)
				}, excluded, expected, budget, normalized.MaterialSets)
				if err != nil {
					return err
				}
				prepared, err := artifactService.MaterializeInputs(ctx, runID, checked)
				if err != nil {
					return err
				}
				if target != nil {
					if err := materializeFindingCheck(ctx, runs, artifactService, stored, workflow, *normalized.FindingCheck, *target); err != nil {
						return err
					}
				}
				for slot, input := range prepared.Inputs {
					if input.MediaType == engagementcontract.MediaType && slot != engagementSlot {
						return fmt.Errorf("%w: engagement requires an explicit typed input slot", ErrInvalid)
					}
					if workflow.Inputs[slot].SourceScope == "user" && !scan.ValidNucleiRulepackMetadata(input.MediaType, input.SizeBytes) {
						return fmt.Errorf("%w: rulepack input exceeds its byte limit", ErrInvalid)
					}
				}

				if len(selectedSkills) == 0 {
					stored, err = runs.TransitionRun(
						ctx, runID, runstore.RunInitializing, runstore.RunPending,
						runstore.Reason{Code: "initialized"},
					)
					return err
				}
				stored.SkillSnapshot = append([]agentskills.RunSkillSnapshot(nil), selectedSkills...)
				stored.StateReason = runstore.Reason{Code: runstore.SkillInitializationPendingReason}
				return nil
			})
		})
	}

	err = createPinned()
	if err != nil {
		if ctx.Err() != nil || (!errors.Is(err, runstore.ErrConflict) && !persistencepostgres.IsTransactionConflict(err)) {
			return CreateResult{}, err
		}
		var recovered bool
		stored, recovered, _ = s.runs.LookupRunIdempotency(
			ctx, normalized.OwnerID, normalized.IdempotencyKey, normalized.RequestDigest,
		)
		if !recovered {
			return CreateResult{}, err
		}
		created = false
	}
	return CreateResult{Run: stored, Created: created, Replayed: !created}, nil
}

func normalizePublicCreate(params PublicCreateParams) (PublicCreateParams, error) {
	if params.OwnerID == "" || params.Workflow == "" || params.IdempotencyKey == "" || params.NewRunID == nil {
		return PublicCreateParams{}, fmt.Errorf("%w: required public Run field is missing", ErrInvalid)
	}
	if (params.PinnedWorkflow != nil) != (params.RequestDigest != "") {
		return PublicCreateParams{}, fmt.Errorf("%w: a pinned Workflow and its operation digest must be supplied together", ErrInvalid)
	}
	if params.PinnedWorkflow != nil {
		if !contentdigest.Valid(params.ExpectedWorkflowSHA256) || params.Workflow != params.PinnedWorkflow.Ref.Name+"@"+params.PinnedWorkflow.Ref.Version {
			return PublicCreateParams{}, ErrInvalid
		}
		pinned := params.PinnedWorkflow.Clone()
		params.PinnedWorkflow = &pinned
	}
	labels, err := runtimeconfig.NormalizeLabels(params.RuntimeLabels)
	if err != nil {
		return PublicCreateParams{}, err
	}
	params.RuntimeLabels = labels
	// PlacementRequirements checks every label before we detach the map.
	params.requiredPlacementLabels, err = params.MetadataLabels.PlacementRequirements()
	if err != nil {
		return PublicCreateParams{}, fmt.Errorf("%w: invalid Run metadata or placement labels: %v", ErrInvalid, err)
	}
	params.MetadataLabels = params.MetadataLabels.Clone()
	params.Parameters = clone.Map(params.Parameters)
	params.Inputs = contracts.CloneArtifactRefs(params.Inputs)
	if params.MaterialSets != nil {
		if params.ProjectID == nil || params.PinnedWorkflow != nil || params.FindingCheck != nil || len(params.MaterialSets) > contracts.MaxSelectedMaterials {
			return PublicCreateParams{}, ErrInvalid
		}
		sets := make(map[string][]contracts.ArtifactRef, len(params.MaterialSets))
		for slot, members := range params.MaterialSets {
			if _, bound := params.Inputs[slot]; bound || members == nil || len(members) > contracts.MaxSelectedMaterials || contracts.ValidateArtifactName(slot) != nil {
				return PublicCreateParams{}, ErrInvalid
			}
			unique := make(map[string]contracts.ArtifactRef, len(members))
			for _, ref := range members {
				if ref.ValidateExact() != nil {
					return PublicCreateParams{}, ErrInvalid
				}
				unique[ref.Key()] = ref.Clone()
			}
			refs := make([]contracts.ArtifactRef, 0, len(unique))
			for _, key := range sortedInputSlots(unique) {
				refs = append(refs, unique[key])
			}
			sets[slot] = refs
		}
		params.MaterialSets = sets
	}
	if params.FindingCheck != nil {
		if params.ProjectID == nil || params.FindingCheck.Validate() != nil {
			return PublicCreateParams{}, fmt.Errorf("%w: Finding validation requires a valid Project selection", ErrInvalid)
		}
		check := params.FindingCheck.Clone()
		params.FindingCheck = &check
	}
	if params.ProjectID != nil {
		projectID := *params.ProjectID
		if projectID == "" {
			return PublicCreateParams{}, fmt.Errorf("%w: Project identity is empty", ErrInvalid)
		}
		params.ProjectID = &projectID
	}
	// Pinned submissions bind their own journaled operation. An ordinary
	// public request binds the exact normalized inputs used for creation.
	if params.PinnedWorkflow == nil {
		params.RequestDigest, err = publicRequestDigest(params)
		if err != nil {
			return PublicCreateParams{}, fmt.Errorf("digest Run request: %w", err)
		}
	}
	return params, nil
}

func validateWorkflowInputs(
	workflow resolved.ResolvedWorkflow,
	parameters map[string]string,
	inputs map[string]contracts.ArtifactRef,
) error {
	return validateSelectedInputs(workflow, parameters, inputs, nil)
}

func validateSelectedInputs(workflow resolved.ResolvedWorkflow, parameters map[string]string, inputs map[string]contracts.ArtifactRef, sets map[string][]contracts.ArtifactRef) error {
	for name, refs := range sets {
		slot := workflow.Inputs[name]
		if !slot.MaterialSet || slot.Required && len(refs) == 0 {
			return fmt.Errorf("%w: invalid material selection for %q", ErrInvalid, name)
		}
	}
	if err := workflow.ValidateParameterValues(parameters); err != nil {
		return fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	for name := range parameters {
		if _, ok := workflow.Parameters[name]; !ok {
			return fmt.Errorf("%w: unknown parameter %q", ErrInvalid, name)
		}
	}
	for name, slot := range workflow.Parameters {
		if _, ok := parameters[name]; slot.Required && !ok {
			return fmt.Errorf("%w: required parameter %q is missing", ErrInvalid, name)
		}
	}
	for _, stage := range workflow.Stages {
		if stage.ScanPlan != nil {
			continue // The scan Planner owns its generated per-job parameters.
		}
		for _, agent := range stage.Agents {
			if !agent.Template.IsToolWorker() || agent.Template.Execution == nil {
				continue
			}
			arguments := map[string]any{}
			for name, argument := range agent.Template.Execution.Arguments {
				switch argument.Source {
				case "parameter":
					value, err := argument.ResolveParameter(parameters)
					if err != nil {
						return fmt.Errorf("%w: invalid bound tool parameter", ErrInvalid)
					}
					arguments[name] = value
				case "literal":
					arguments[name] = argument.Value
				}
			}
			if agent.Template.Execution.Tool == "scan_nuclei" {
				if err := scan.ValidateNucleiArguments(arguments); err != nil {
					return fmt.Errorf("%w: invalid Nuclei inputs", ErrInvalid)
				}
			}
		}
	}
	for name, ref := range inputs {
		if _, ok := workflow.Inputs[name]; !ok {
			return fmt.Errorf("%w: unknown input artifact %q", ErrInvalid, name)
		}
		if err := ref.Validate(); err != nil {
			return fmt.Errorf("%w: invalid input artifact %q", ErrInvalid, name)
		}
	}
	for name, slot := range workflow.Inputs {
		if _, ok := inputs[name]; slot.Required && !ok && len(sets[name]) == 0 {
			return fmt.Errorf("%w: required input artifact %q is missing", ErrInvalid, name)
		}
	}
	return nil
}

// inputSourceScope derives scope from authenticated owner and validated catalog
// authority. Only the narrow rulepack override changes a Project input source.
func inputSourceScope(ownerID string, projectID *string, override string) (artifacts.Scope, error) {
	if override != "" && override != "user" {
		return artifacts.Scope{}, ErrInvalid
	}
	if projectID == nil || override == "user" {
		return artifacts.UserScope(ownerID)
	}
	return artifacts.ProjectScope(*projectID)
}

func sortedInputSlots[T any](source map[string]T) []string {
	result := make([]string, 0, len(source))
	for slot := range source {
		result = append(result, slot)
	}
	sort.Strings(result)
	return result
}
