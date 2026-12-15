package resolved

import (
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestServerArgumentsUseOnlyDeclaredSources(t *testing.T) {
	op := ServerOperationConfig{Arguments: map[string]contracts.ToolArgumentBinding{
		"mode":     {Source: "literal", Value: "exact"},
		"language": {Source: "parameter", Name: "locale"},
		"fallback": {Source: "parameter", Name: "missing", Default: "default"},
	}}
	args, err := op.ResolveArguments(map[string]string{"locale": "  ru  ", "unrelated": "extra"})
	if err != nil || len(args) != 3 || args["language"] != "  ru  " || args["mode"] != "exact" || args["fallback"] != "default" {
		t.Fatalf("arguments=%v err=%v", args, err)
	}
	if _, err := op.ResolveArguments(nil); err == nil {
		t.Fatal("missing parameter accepted")
	}
	for _, source := range []string{"decision", "artifact", "unknown"} {
		op.Arguments["extra"] = contracts.ToolArgumentBinding{Source: source, Name: "input"}
		if _, err := op.ResolveArguments(map[string]string{"locale": "en"}); err == nil {
			t.Fatalf("accepted %q", source)
		}
	}
}

func TestQuestionHandoffValidatesBothReaders(t *testing.T) {
	for _, producerID := range []string{"text-artifacts", "inquiry-design"} {
		t.Run(producerID, func(t *testing.T) { checkQuestionHandoffValidatesBothReaders(t, producerID) })
	}
}
func checkQuestionHandoffValidatesBothReaders(t *testing.T, producerID string) {
	worker := func(tools ...string) ResolvedStage {
		return ResolvedStage{
			Planner: PlannerRef{PlannerID: "passthrough", Version: "1"},
			Agents: map[string]ResolvedAgentBinding{"author": {Namespace: "ask", Template: contracts.ResolvedAgentTemplate{
				Toolsets: []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "text-artifacts", Version: "1"}, Tools: tools}},
			}}},
			Context: StageContext{Artifacts: map[string]ContextArtifact{"state": {Namespace: "inputs", Name: "goal", Required: true}}},
		}
	}
	producer := worker("propose_questions", "request_review")
	producer.Agents["author"].Template.Toolsets[0].Ref.ToolsetID = producerID
	producer.Result.Artifacts = map[string]ArtifactSlot{"decision": {Required: true, From: &ArtifactBinding{Namespace: "ask", Name: "decision"}}}
	producer.ResultGate = &ResultGate{Field: "kind", Artifact: "decision", Equals: "stop", NextStage: "exit"}
	producer.On.Succeeded = TransitionAction{Kind: TransitionNext, NextStage: "select"}
	reader := worker("choose_question")
	reader.Context.Artifacts["menu"] = ContextArtifact{Namespace: "ask", Name: "decision", Required: true}
	op := ResolvedStage{Operation: &ServerOperationConfig{Ref: contracts.SelectQuestion}, Context: StageContext{Artifacts: map[string]ContextArtifact{"menu": reader.Context.Artifacts["menu"]}}}
	w := ResolvedWorkflow{Stages: map[string]ResolvedStage{}}
	for _, next := range []ResolvedStage{reader, op} {
		w.Stages["select"] = next
		if producerID == "inquiry-design" {
			ts := &producer.Agents["author"].Template.Toolsets[0]
			complete := ts.Tools
			ts.Tools = complete[:1]
			if w.validateQuestionHandoff(producer) == nil {
				t.Fatal("incomplete decision owner accepted")
			}
			ts.Tools = complete
			producer.Result.Artifacts["extra"] = ArtifactSlot{}
			if w.validateQuestionHandoff(producer) == nil {
				t.Fatal("extra output accepted")
			}
			delete(producer.Result.Artifacts, "extra")
		}
		if !producer.ProposesQuestions() {
			t.Fatal("missing decision handoff")
		}
		if err := w.validateQuestionHandoff(producer); err != nil {
			t.Fatal(err)
		}
		w.Stages["exit"] = next
		if w.validateQuestionHandoff(producer) == nil {
			t.Fatal("stop was routed to a second menu reader")
		}
		delete(w.Stages, "exit")
		if next.Operation == nil {
			state := next.Context.Artifacts["state"]
			next.Context.Artifacts["state"] = ContextArtifact{Namespace: "inputs", Name: "different", Required: true}
			if w.validateQuestionHandoff(producer) == nil {
				t.Fatal("mismatched selector state accepted")
			}
			next.Context.Artifacts["state"] = state
		}
		producer.ResultGate.Equals = "menu"
		if w.validateQuestionHandoff(producer) == nil {
			t.Fatal("stop can reach the menu reader")
		}
		producer.ResultGate.Equals = "stop"
		next.Context.Artifacts["menu"] = ContextArtifact{Namespace: "other", Name: "decision", Required: true}
		if w.validateQuestionHandoff(producer) == nil {
			t.Fatal("wrong proposal accepted")
		}
	}
}
