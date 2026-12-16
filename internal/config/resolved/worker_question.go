package resolved

import (
	"fmt"
	"reflect"
	"strconv"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
)

const AskHumanAction = "ask_human"

func (s ResolvedStage) CanAskHuman() bool {
	return s.ActionGate != nil && s.ActionGate.AskHuman
}

// SelectQuestion uses the same pinned target and binding validation as a typed
// call. The private intent has no selectable alias or model-defined arguments.
func (s ResolvedStage) SelectQuestion() (Selection, error) {
	if !s.CanAskHuman() {
		return Selection{}, fmt.Errorf("unauthorized question")
	}
	return s.ActionGate.selectAction(AskHumanAction, nil, map[string]string{})
}

func validateAuthor(s ResolvedStage) error {
	g := s.ActionGate
	if !s.CanAskHuman() || g.Menu != nil || g.Field != "" || g.Artifact != "" || len(g.Choices) != 1 || len(g.VisibleParameters)+len(g.Sources) != 0 ||
		s.CheckBeforeNext || s.ResultGate != nil || s.Operation != nil || s.On.Summarized != nil ||
		s.On.Succeeded.Kind != TransitionSucceed || s.On.Failed.Kind != TransitionFail || s.On.Interrupted.Kind != TransitionFail || !s.ChecksWorkerResults() || len(s.Result.Artifacts) != 1 || len(s.WorkflowOutputs) != 1 ||
		s.Context.Workspace != nil || len(s.Context.Documents) > 0 || s.TokenGrant != nil {
		return fmt.Errorf("askHuman requires a single isolated terminal author")
	}
	target := g.Choices[AskHumanAction]
	for _, a := range s.Agents {
		ref := a.Template.Ref
		if target.Agent != ref.TemplateID+"@"+ref.Version || target.Digest != ref.Digest || target.Workflow != "" || target.NextStage == "" || len(target.Parameters) != 0 || target.Kind != "" || target.Tokens != 0 {
			return fmt.Errorf("question does not pin the original author")
		}
	}
	for _, slot := range s.Result.Artifacts {
		if !slot.Required {
			return fmt.Errorf("author report must be required")
		}
	}
	for _, src := range s.Context.Artifacts {
		if src.Namespace != "inputs" || !src.Required {
			return fmt.Errorf("author needs exact inputs")
		}
	}
	return nil
}

// CompileHumanQuestion clones the one logical author after resolution. No
// selector, input or model is looked up again when a reply arrives.
func (w *ResolvedWorkflow) CompileHumanQuestion(name string, f HumanInputForm, limit int) error {
	if limit < 1 || limit > 2 || limit == 2 && (name == "owner_follow_up" || name == "finish_author") || len(w.Stages) != 1 || name != w.EntryStage || w.Stages[name].ActionGate != nil || name == "owner_input" || name == "resume_author" || f.Validate() != nil {
		return fmt.Errorf("askHuman requires one standalone author")
	}
	author := w.Stages[name]
	resume := cloneStage(author)
	gate := &ActionGate{AskHuman: true, Choices: map[string]ActionTarget{}}
	for _, a := range author.Agents {
		ref := a.Template.Ref
		gate.Choices[AskHumanAction] = ActionTarget{Agent: ref.TemplateID + "@" + ref.Version, Digest: ref.Digest, NextStage: "owner_input"}
	}
	author.ActionGate = gate
	if err := validateAuthor(author); err != nil {
		return err
	}
	literal := func(v string) contracts.ToolArgumentBinding {
		return contracts.ToolArgumentBinding{Source: "literal", Value: v}
	}
	fail := TransitionAction{Kind: TransitionFail}
	w.Stages[name] = author
	w.Stages["resume_author"] = resume
	w.Stages["owner_input"] = ResolvedStage{
		Objective: "Wait for the Run owner", Session: contracts.WorkerSessionIsolated, MaxSubtasks: w.MaxSubtasks, StageTimeoutSeconds: w.StageTimeoutSeconds,
		Operation: &ServerOperationConfig{Ref: contracts.HumanInputOperation, Arguments: map[string]contracts.ToolArgumentBinding{
			"question": literal(f.Question), "options": literal(strings.Join(f.Options, ",")), "timeout_seconds": literal(strconv.Itoa(f.TimeoutSeconds)),
		}},
		Context: StageContext{Artifacts: map[string]ContextArtifact{}}, Result: StageResultContract{Artifacts: map[string]ArtifactSlot{}},
		Agents: map[string]ResolvedAgentBinding{}, ExecutionConfig: ResolvedStageExecutionConfig{Agents: map[string]ResolvedConsumerExecutionConfig{}},
		WorkflowOutputs: map[string]string{}, On: StageTransitions{Succeeded: TransitionAction{Kind: TransitionNext, NextStage: "resume_author"}, Failed: fail, Interrupted: fail},
	}
	if limit == 2 {
		second := cloneStage(author)
		target := second.ActionGate.Choices[AskHumanAction]
		target.NextStage = "owner_follow_up"
		second.ActionGate.Choices[AskHumanAction] = target
		follow := cloneStage(w.Stages["owner_input"])
		follow.On.Succeeded.NextStage = "finish_author"
		w.Stages["resume_author"] = second
		w.Stages["owner_follow_up"] = follow
		w.Stages["finish_author"] = resume
	}
	return nil
}

func (w ResolvedWorkflow) validateHumanQuestion() error {
	first := w.Stages[w.EntryStage]
	if !first.CanAskHuman() {
		for _, s := range w.Stages {
			if s.CanAskHuman() {
				return fmt.Errorf("askHuman must start at the entry stage")
			}
		}
		return nil
	}
	if w.AuditTask != nil || w.TokenBudget != nil || len(w.Stages) != 3 && len(w.Stages) != 5 {
		return fmt.Errorf("askHuman requires an ordinary standalone author")
	}
	// Rebuild the closed linear graph from the first exact author. This
	// also checks the follow-up policy, both stop edges and the final author.
	selected, err := first.SelectQuestion()
	if err != nil {
		return err
	}
	wait := w.Stages[selected.Next]
	if wait.Operation == nil || wait.Operation.Ref != contracts.HumanInputOperation {
		return fmt.Errorf("invalid owner input target")
	}
	form, err := InputForm(wait.Operation.Arguments)
	if err != nil {
		return err
	}
	for _, agent := range first.Agents {
		management := contracts.EffectiveContextManagement(agent.ContextManagement, agent.Template)
		if err := contracts.ValidateQuestionAuthor(form.Options, agent.Template, first.Session, management); err != nil {
			return err
		}
		if len(w.Stages) == 5 && management.IsCompact() {
			return fmt.Errorf("two owner questions require context strategy none")
		}
	}
	first.ActionGate = nil
	expected := w
	expected.Stages = map[string]ResolvedStage{w.EntryStage: first}
	if err := expected.CompileHumanQuestion(w.EntryStage, form, (len(w.Stages)-1)/2); err != nil {
		return err
	}
	for name, stage := range expected.Stages {
		other, ok := w.Stages[name]
		if !ok || stage.Operation == nil && !reflect.DeepEqual(other, stage) ||
			stage.Operation != nil && (!reflect.DeepEqual(other.Operation, stage.Operation) || !reflect.DeepEqual(other.On, stage.On)) {
			return fmt.Errorf("invalid author graph at %q", name)
		}
	}
	return nil
}
