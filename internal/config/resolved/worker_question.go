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
func (w *ResolvedWorkflow) CompileHumanQuestion(name string, f HumanInputForm) error {
	if len(w.Stages) != 1 || name != w.EntryStage || w.Stages[name].ActionGate != nil || name == "owner_input" || name == "resume_author" || f.Validate() != nil {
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
	return nil
}

func (w ResolvedWorkflow) validateHumanQuestion() error {
	for name, author := range w.Stages {
		if !author.CanAskHuman() {
			continue
		}
		if name != w.EntryStage || w.AuditTask != nil || w.TokenBudget != nil || len(w.Stages) != 3 {
			return fmt.Errorf("askHuman requires an ordinary standalone author")
		}
		selected, err := author.SelectQuestion()
		if err != nil {
			return err
		}
		wait := w.Stages[selected.Next]
		if wait.Operation == nil || wait.Operation.Ref != contracts.HumanInputOperation || wait.On.Succeeded.NextStage == name {
			return fmt.Errorf("invalid owner input target")
		}
		form, err := InputForm(wait.Operation.Arguments)
		if err != nil {
			return err
		}
		for _, agent := range author.Agents {
			if err := contracts.ValidateQuestionAuthor(form.Options, agent.Template, author.Session, contracts.EffectiveContextManagement(agent.ContextManagement, agent.Template)); err != nil {
				return err
			}
		}
		author.ActionGate = nil
		if !reflect.DeepEqual(author, w.Stages[wait.On.Succeeded.NextStage]) {
			return fmt.Errorf("resumed author differs from the original")
		}
	}
	return nil
}
