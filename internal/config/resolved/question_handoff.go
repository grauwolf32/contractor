package resolved

import (
	"fmt"
	"slices"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func (s ResolvedStage) inquiryTool(name string) bool {
	if s.Planner.Selector() != PassthroughPlanner || len(s.Agents) != 1 {
		return false
	}
	for _, a := range s.Agents {
		for _, ts := range a.Template.Toolsets {
			if ts.Ref.Version == "1" && (ts.Ref.ToolsetID == "text-artifacts" || ts.Ref.ToolsetID == "inquiry-design") && slices.Contains(ts.Tools, name) {
				return true
			}
		}
	}
	return false
}

// ProposesQuestions identifies the versioned producer, independently of
// the Workflow ID and the name given to the proposal Stage.
func (s ResolvedStage) ProposesQuestions() bool {
	return s.inquiryTool("propose_questions") && s.inquiryTool("request_review")
}

// A menu can be consumed by either reader. A review request has to leave
// through the stop edge before either reader can see it.
func (w ResolvedWorkflow) validateQuestionHandoff(s ResolvedStage) error {
	for _, a := range s.Agents {
		for _, ts := range a.Template.Toolsets {
			if ts.Ref != (contracts.ToolsetRef{ToolsetID: "inquiry-design", Version: "1"}) {
				continue
			}
			if !s.ProposesQuestions() || !slices.Contains(ts.Tools, "propose_questions") || !slices.Contains(ts.Tools, "request_review") {
				return fmt.Errorf("inquiry design requires a single passthrough producer with both decision tools")
			}
			slot := s.Result.Artifacts["decision"]
			if len(s.Result.Artifacts) != 1 || !slot.Required || s.ResultGate == nil || s.ResultGate.Artifact != "decision" {
				return fmt.Errorf("inquiry design requires only the decision output")
			}
		}
	}
	if !s.ProposesQuestions() {
		return nil
	}
	g := s.ResultGate
	state := s.Context.Artifacts["state"]
	if !state.Required || g == nil || g.Field != "kind" || g.Equals != "stop" || s.ActionGate != nil {
		return fmt.Errorf("question proposal requires pinned state and explicit stop edge")
	}
	out := s.Result.Artifacts[g.Artifact].From
	if out == nil || out.Name != "decision" {
		return fmt.Errorf("question proposal requires a decision binding")
	}
	for _, a := range s.Agents {
		if a.Namespace != out.Namespace {
			return fmt.Errorf("proposal producer does not own decision")
		}
	}
	stop := w.Stages[g.NextStage]
	if stop.inquiryTool("choose_question") || (stop.Operation != nil && stop.Operation.Ref == contracts.SelectQuestion) {
		return fmt.Errorf("question review cannot go to a menu selector")
	}
	consumer := w.Stages[s.On.Succeeded.NextStage]
	in := consumer.Context.Artifacts["menu"]
	if !in.Required || in.Namespace != out.Namespace || in.Name != out.Name {
		return fmt.Errorf("question selector must consume the proposal result")
	}
	if consumer.Operation != nil && consumer.Operation.Ref == contracts.SelectQuestion {
		return nil
	}
	if !consumer.inquiryTool("choose_question") || consumer.Context.Artifacts["state"] != state {
		return fmt.Errorf("question selection needs the original state and menu")
	}
	return nil
}
