package resolved

import (
	"fmt"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// ApplyStageModelDefaults materializes the captured deployment choices for
// canonical role policies. It also runs after a transition override so a
// Passthrough-to-Streamline continuation gets the pinned Planner choice.
// Explicit model-specific policies are preserved.
func ApplyStageModelDefaults(stage *ResolvedStage) {
	origin := "server.modelSelection."
	if stage.ProjectModelDefaults {
		origin = "project.modelSelection."
	}
	replace := func(selection *ResolvedConsumerExecutionConfig, role string) {
		canonical := role
		if role == "worker" {
			if _, ok := stage.ModelDefaults["assistant"]; ok {
				role = "assistant"
			}
		}
		policy, ok := stage.ModelDefaults[role]
		if !ok {
			return
		}
		if selection.ModelPolicy.Ref.PolicyID == canonical && selection.ModelPolicy.Ref.Version == policy.Ref.Version {
			setConsumerModelPolicy(selection, policy)
			selection.Origins.ModelPolicy = origin + role
		}
	}
	if stage.ExecutionConfig.Planner != nil {
		replace(stage.ExecutionConfig.Planner, "planner")
	}
	for name, binding := range stage.Agents {
		if binding.Template.IsToolWorker() {
			continue
		}
		selection := stage.ExecutionConfig.Agents[name]
		replace(&selection, "worker")
		replace(&selection, "audit_completion_worker")
		if selection.SummarizerModelPolicy != nil && selection.SummarizerModelPolicy.ModelSource == nil {
			source := selection.SummarizerModelPolicy.Ref
			if policy, ok := stage.ModelDefaults["summarizer"]; ok && source.PolicyID == "summarizer" && source.Version == policy.Ref.Version {
				copy := policy.Clone()
				selection.SummarizerModelPolicy = &copy
				selection.Origins.SummarizerModelPolicy = origin + "summarizer"
			}
		}
		stage.ExecutionConfig.Agents[name] = selection
	}
}

// setConsumerModelPolicy also retargets already inherited auxiliary routes.
// An explicit model source and every auxiliary spending limit stay pinned.
func setConsumerModelPolicy(selection *ResolvedConsumerExecutionConfig, policy contracts.ResolvedModelPolicy) {
	previous := selection.ModelPolicy.Ref
	selection.ModelPolicy = policy.Clone()
	for _, auxiliary := range []*contracts.ResolvedModelPolicy{selection.SummarizerModelPolicy, selection.CompactorModelPolicy} {
		if auxiliary != nil && auxiliary.ModelSource != nil && auxiliary.ModelSource.Ref == previous {
			source := policy.Clone()
			auxiliary.ModelSource = &source
		}
	}
}

// ApplyStageAuxiliaryModels captures inheritance only while preparing a new
// execution. Snapshot validation replays the captured sources without consulting
// the current catalog or interpreting an explicit pin as an inheritance request.
func ApplyStageAuxiliaryModels(stage *ResolvedStage) {
	bind := func(policy *contracts.ResolvedModelPolicy, role string, parent contracts.ResolvedModelPolicy) {
		if policy == nil || policy.Ref.PolicyID != role || parent.Ref.PolicyID == "" {
			return
		}
		if role == "summarizer" {
			if selected, ok := stage.ModelDefaults[role]; ok {
				parent = selected
			}
		}
		source := parent.Clone()
		policy.ModelSource = &source
	}
	bindSelection := func(selection *ResolvedConsumerExecutionConfig) {
		if selection == nil {
			return
		}
		bind(selection.SummarizerModelPolicy, "summarizer", selection.ModelPolicy)
		bind(selection.CompactorModelPolicy, "compactor", selection.ModelPolicy)
	}
	bindSelection(stage.ExecutionConfig.Planner)
	for name, selection := range stage.ExecutionConfig.Agents {
		bindSelection(&selection)
		stage.ExecutionConfig.Agents[name] = selection
	}
	bindOverride := func(patch *ResolvedExecutionSelectionOverride, base *ResolvedConsumerExecutionConfig) {
		var parent contracts.ResolvedModelPolicy
		if base != nil {
			parent = base.ModelPolicy
		}
		if patch.ModelPolicy != nil {
			parent = *patch.ModelPolicy
		}
		if selected, ok := stage.ModelDefaults[parent.Ref.PolicyID]; ok && selected.Ref.Version == parent.Ref.Version {
			parent = selected
		}
		bind(patch.SummarizerModelPolicy, "summarizer", parent)
		bind(patch.CompactorModelPolicy, "compactor", parent)
	}
	for _, item := range stage.On.Actions() {
		if item.Action.Kind != TransitionEscalate || item.Action.Escalate == nil {
			continue
		}
		patch := &item.Action.Escalate.ExecutionConfig.Override
		if patch.Planner != nil {
			bindOverride(patch.Planner, stage.ExecutionConfig.Planner)
		}
		for name, override := range patch.Agents {
			base := stage.ExecutionConfig.Agents[name]
			bindOverride(&override, &base)
			patch.Agents[name] = override
		}
	}
}

func validateModelDefaults(defaults map[string]contracts.ResolvedModelPolicy) error {
	if _, assistant := defaults["assistant"]; assistant {
		if _, worker := defaults["worker"]; worker {
			return fmt.Errorf("conflicting captured Worker and Assistant defaults")
		}
	}
	if len(defaults) > 4 {
		return fmt.Errorf("too many captured role model defaults")
	}
	for role, policy := range defaults {
		var err error
		switch role {
		case "planner":
			err = ValidatePlannerModelPolicy(policy)
		case "summarizer":
			err = policy.ValidateForWorkerSummarizer()
		case "worker", "audit_completion_worker", "assistant":
			err = policy.ValidateForWorker(true)
		default:
			return fmt.Errorf("unknown captured model role")
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// VisitModelRoutes enumerates the effective inference routes for one attempt.
// A policy budget can inherit its consumer's model, independently of its limits.
func (cfg ResolvedStageExecutionConfig) VisitModelRoutes(visit func(alias, origin string)) {
	add := func(role string, c ResolvedConsumerExecutionConfig) {
		route := func(role string, p *contracts.ResolvedModelPolicy, origin string) {
			if p == nil {
				return
			}
			if p.ModelSource != nil && p.ModelSource.Ref == c.ModelPolicy.Ref {
				origin = c.Origins.ModelPolicy
			}
			source := "workflow"
			if strings.HasPrefix(origin, "server.modelSelection.") {
				source = "server"
			}
			if strings.HasPrefix(origin, "project.modelSelection.") {
				source = "project"
			}
			visit(p.InferencePolicy().Model, role+"."+source)
		}
		route(role, &c.ModelPolicy, c.Origins.ModelPolicy)
		route("summarizer", c.SummarizerModelPolicy, c.Origins.SummarizerModelPolicy)
		route("compactor", c.CompactorModelPolicy, c.Origins.CompactorModelPolicy)
	}
	if cfg.Planner != nil {
		add("planner", *cfg.Planner)
	}
	for _, c := range cfg.Agents {
		if c.ModelPolicy.Model != "" {
			add("worker", c)
		}
	}
}
