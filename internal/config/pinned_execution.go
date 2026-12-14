package config

import (
	"context"
	"fmt"
	"reflect"

	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// ResolvePinnedRunWorkflow validates a trusted retained Eval binding without
// consulting mutable deployment defaults. Catalog dependency digests must still
// exist exactly, and credentials are rechecked under the caller's lifecycle guard.
func (s *Snapshot) validatePinnedWorkflow(pinned resolved.ResolvedWorkflow) error {
	current, err := s.Workflow(pinned.Ref.Name + "@" + pinned.Ref.Version)
	if err != nil || current.Ref != pinned.Ref || !reflect.DeepEqual(current.TokenBudget, pinned.TokenBudget) {
		return fmt.Errorf("%w: pinned Workflow no longer matches the catalog", contentdigest.ErrPinnedSelectionChanged)
	}
	checkPolicy := func(policy contracts.ResolvedModelPolicy) error {
		if policy.IsZero() {
			return nil
		}
		if source := policy.ModelSource; source != nil {
			current, err := s.ModelPolicy(source.Ref.PolicyID + "@" + source.Ref.Version)
			if err != nil || !reflect.DeepEqual(current, *source) {
				return fmt.Errorf("%w: pinned modelSource no longer matches the catalog", contentdigest.ErrPinnedSelectionChanged)
			}
			policy.ModelSource = nil
		}
		current, err := s.ModelPolicy(policy.Ref.PolicyID + "@" + policy.Ref.Version)
		if err != nil || !reflect.DeepEqual(current, policy) {
			return fmt.Errorf("%w: pinned ModelPolicy no longer matches the catalog", contentdigest.ErrPinnedSelectionChanged)
		}
		return nil
	}
	checkSelection := func(selection resolved.ResolvedConsumerExecutionConfig) error {
		if err := checkPolicy(selection.ModelPolicy); err != nil {
			return err
		}
		for _, policy := range []*contracts.ResolvedModelPolicy{
			selection.SummarizerModelPolicy, selection.CompactorModelPolicy,
		} {
			if policy == nil {
				continue
			}
			if err := checkPolicy(*policy); err != nil {
				return err
			}
		}
		if selection.LLMGateway != nil {
			ref := selection.LLMGateway.Ref
			current, err := s.LLMGateway(ref.GatewayID + "@" + ref.Version)
			if err != nil || !reflect.DeepEqual(current, *selection.LLMGateway) {
				return fmt.Errorf("%w: pinned LLMGatewayConfig no longer matches the catalog", contentdigest.ErrPinnedSelectionChanged)
			}
		}
		return nil
	}
	for stageName, stage := range pinned.Stages {
		for _, policy := range stage.ModelDefaults {
			if err := checkPolicy(policy); err != nil {
				return err
			}
		}
		baseline, ok := current.Stages[stageName]
		if !ok || !reflect.DeepEqual(baseline.ActionGate, stage.ActionGate) || !reflect.DeepEqual(baseline.ResultGate, stage.ResultGate) || !reflect.DeepEqual(baseline.TokenGrant, stage.TokenGrant) || !reflect.DeepEqual(baseline.PlannerContextManagement, stage.PlannerContextManagement) {
			return fmt.Errorf("%w: pinned Stage no longer matches the catalog", contentdigest.ErrPinnedSelectionChanged)
		}
		for name, binding := range stage.Agents {
			original, ok := baseline.Agents[name]
			if !ok || !reflect.DeepEqual(original.Template, binding.Template) {
				return fmt.Errorf("%w: pinned AgentTemplate no longer matches the catalog", contentdigest.ErrPinnedSelectionChanged)
			}
			if err := checkSelection(stage.ExecutionConfig.Agents[name]); err != nil {
				return err
			}
		}
		if stage.ExecutionConfig.Planner != nil {
			if err := checkSelection(*stage.ExecutionConfig.Planner); err != nil {
				return err
			}
		}

		for _, item := range stage.On.Actions() {
			if item.Action.Escalate == nil {
				continue
			}
			effective := item.Action.Escalate.ExecutionConfig.Effective
			if effective.Planner != nil {
				if err := checkSelection(*effective.Planner); err != nil {
					return err
				}
			}
			for _, selection := range effective.Agents {
				if err := checkSelection(selection); err != nil {
					return err
				}
			}
		}

	}
	if err := resolved.ValidateWorkflowExecutionConfigs(pinned); err != nil {
		return err
	}
	if err := resolved.ValidateWorkflowGraph(pinned); err != nil {
		return err
	}
	return nil
}

func (s *Snapshot) ResolvePinnedRunWorkflow(ctx context.Context, pinned resolved.ResolvedWorkflow, credentials resolved.CredentialLookup) (resolved.ResolvedWorkflow, error) {
	if err := s.validatePinnedWorkflow(pinned); err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	if err := resolved.ValidateResolvedWorkflowCredentials(ctx, pinned, credentials); err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	return pinned.Clone(), nil
}

// ResolvePinnedAuditProfile preserves a prepared Eval's exact Workflow model
// bindings while rejecting catalog dependency drift. Credential use is checked
// by the ordinary Audit start transaction, just as for a newly selected draft.
func (s *Snapshot) ResolvePinnedAuditProfile(_ context.Context, pinned auditprofile.PinnedProgram) (auditprofile.PinnedProgram, error) {
	current, err := s.AuditProfile(pinned.Ref.Name + "@" + pinned.Ref.Version)
	if err != nil || len(current.Workflows) != len(pinned.Workflows) {
		return auditprofile.PinnedProgram{}, contentdigest.ErrPinnedSelectionChanged
	}
	// Compare catalog-owned profile content with the retained effective closure.
	// Its digest includes the captured models and may differ from the catalog's
	// digest even while every catalog dependency remains unchanged.
	for role, binding := range pinned.Workflows {
		catalogBinding, ok := current.Workflows[role]
		if !ok {
			return auditprofile.PinnedProgram{}, contentdigest.ErrPinnedSelectionChanged
		}
		if err := s.validatePinnedWorkflow(binding); err != nil {
			return auditprofile.PinnedProgram{}, err
		}
		// Rebuild only the captured model layer over the current immutable
		// Workflow. Comparing the full result also detects catalog instruction,
		// transition or input drift under an unchanged Workflow selector.
		for name, stage := range catalogBinding.Stages {
			retained, ok := binding.Stages[name]
			if !ok {
				return auditprofile.PinnedProgram{}, contentdigest.ErrPinnedSelectionChanged
			}
			stage.ProjectModelDefaults = retained.ProjectModelDefaults
			stage.ModelDefaults = retained.ModelDefaults
			resolved.ApplyStageModelDefaults(&stage)
			restoreCapturedModelSources(&stage, retained)
			catalogBinding.Stages[name] = stage
		}
		if err := resolved.ResolveEscalationVariants(&catalogBinding); err != nil {
			return auditprofile.PinnedProgram{}, err
		}
		if !reflect.DeepEqual(catalogBinding, binding) {
			return auditprofile.PinnedProgram{}, contentdigest.ErrPinnedSelectionChanged
		}
		current.Workflows[role] = catalogBinding
	}
	current.Ref.Digest, err = current.Digest()
	if err != nil || !reflect.DeepEqual(current, pinned) {
		return auditprofile.PinnedProgram{}, contentdigest.ErrPinnedSelectionChanged
	}
	return pinned.Clone(), nil
}

func (m *Manager) ResolvePinnedAuditProfile(ctx context.Context, pinned auditprofile.PinnedProgram) (auditprofile.PinnedProgram, error) {
	return m.Snapshot().ResolvePinnedAuditProfile(ctx, pinned)
}

func (m *Manager) ResolvePinnedRunWorkflow(ctx context.Context, pinned resolved.ResolvedWorkflow, credentials resolved.CredentialLookup) (resolved.ResolvedWorkflow, error) {
	return m.Snapshot().ResolvePinnedRunWorkflow(ctx, pinned, credentials)
}

// restoreCapturedModelSources replays only composition metadata whose complete
// policy bodies have already been checked against the immutable catalog.
func restoreCapturedModelSources(stage *resolved.ResolvedStage, retained resolved.ResolvedStage) {
	copySource := func(target, source *contracts.ResolvedModelPolicy) {
		if target != nil && source != nil && source.ModelSource != nil {
			copy := source.ModelSource.Clone()
			target.ModelSource = &copy
		}
	}
	copySelection := func(target *resolved.ResolvedConsumerExecutionConfig, source *resolved.ResolvedConsumerExecutionConfig) {
		if target == nil || source == nil {
			return
		}
		copySource(target.SummarizerModelPolicy, source.SummarizerModelPolicy)
		copySource(target.CompactorModelPolicy, source.CompactorModelPolicy)
	}
	copySelection(stage.ExecutionConfig.Planner, retained.ExecutionConfig.Planner)
	for name, selection := range stage.ExecutionConfig.Agents {
		source := retained.ExecutionConfig.Agents[name]
		copySelection(&selection, &source)
		stage.ExecutionConfig.Agents[name] = selection
	}
	captured := retained.On.Actions()
	for _, item := range stage.On.Actions() {
		if item.Action.Escalate == nil {
			continue
		}
		for _, saved := range captured {
			if saved.Outcome != item.Outcome || saved.Action.Escalate == nil {
				continue
			}
			target, source := &item.Action.Escalate.ExecutionConfig.Override, saved.Action.Escalate.ExecutionConfig.Override
			if target.Planner != nil && source.Planner != nil {
				copySource(target.Planner.CompactorModelPolicy, source.Planner.CompactorModelPolicy)
			}
			for name, selection := range target.Agents {
				original := source.Agents[name]
				copySource(selection.SummarizerModelPolicy, original.SummarizerModelPolicy)
				copySource(selection.CompactorModelPolicy, original.CompactorModelPolicy)
				target.Agents[name] = selection
			}
		}
	}
}
