package resolved

import (
	"fmt"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// The action table is the authority for eligibility. A state may offer
// targets from this table, but cannot select a Workflow or change its price.
func validateResearchActions(w ResolvedWorkflow, name string, s ResolvedStage) error {
	if s.Operation != nil && s.Operation.Ref == contracts.ApplyActionResult {
		if w.TokenBudget == nil || !boundResearchUpdate(w, name, s) {
			return fmt.Errorf("apply-action-result requires a Run token budget and an exact selection or comparison path")
		}
	}
	g := s.ActionGate
	if s.Operation == nil || s.Operation.Ref != contracts.SelectAction {
		if g != nil {
			for _, a := range g.Choices {
				if a.Kind != "" || a.Tokens != 0 {
					return fmt.Errorf("research action requires select-action")
				}
			}
		}
		return nil
	}
	p, err := contracts.ParseResearchPolicy(s.Operation.Arguments)
	if err != nil || w.TokenBudget == nil {
		return fmt.Errorf("select-action requires a pinned policy and Run token budget")
	}
	if p.Mode == "finish" {
		if g != nil || s.ResultGate != nil {
			return fmt.Errorf("finish cannot dispatch an action")
		}
		return nil
	}
	if g == nil || s.ResultGate == nil || s.ResultGate.Equals != "stop" || s.ResultGate.Field != "kind" || g.Artifact != "decision" || g.Field != "action" {
		return fmt.Errorf("select-action requires a decision call and stop exit")
	}
	for _, t := range g.Choices {
		a := contracts.ResearchAction{Kind: t.Kind, Tokens: t.Tokens}
		if !a.Valid() {
			return fmt.Errorf("invalid research action")
		}
		cursor := t.NextStage
		var cost int64
		for i := 0; ; i++ {
			stage, ok := w.Stages[cursor]
			if !ok || i > MaxCallStages {
				return fmt.Errorf("invalid research action path")
			}
			if stage.Operation != nil && stage.Operation.Ref == contracts.ArtifactCopyOperation && stage.Result.Artifacts["copied"].From != nil && i > 0 {
				// The compiler's join is the first copy whose output escapes the
				// private branch namespace. Internal copies remain inside it.
				in, out := stage.Context.Artifacts["source"].Namespace, stage.Result.Artifacts["copied"].From.Namespace
				if prefix, found := strings.CutSuffix(cursor, "join"); found && strings.HasPrefix(in, prefix) && !strings.HasPrefix(out, prefix) {
					break
				}
			}
			if i == MaxCallStages || stage.On.Succeeded.Kind != TransitionNext {
				return fmt.Errorf("missing research action join")
			}
			n, err := stage.TokenAmount()
			if err != nil || n > contracts.MaxExactInteger-cost || stage.TokenGrant != nil && stage.TokenGrant.Verification != a.Verification() {
				return fmt.Errorf("incompatible grant purpose or amount")
			}
			cost += n
			for _, edge := range stage.On.Actions() {
				if edge.Action.Retry != nil && n > 0 {
					return fmt.Errorf("a paid action retry requires a new decision")
				}
			}
			cursor = stage.On.Succeeded.NextStage
		}
		if cost != a.Tokens {
			return fmt.Errorf("action grants differ from selection")
		}
	}
	return nil
}

// Bind the opt-in rule to the entire compiled chain, including the last
// state and both terminal paths. Stage validation has checked local shapes.
func validateResearchCoverage(w ResolvedWorkflow) error {
	var policy *contracts.ResearchPolicy
	choices, finishes := 0, 0
	updates := map[string]ResolvedStage{}
	for _, s := range w.Stages {
		if s.Operation == nil {
			continue
		}
		switch s.Operation.Ref {
		case contracts.SelectAction:
			p, err := contracts.ParseResearchPolicy(s.Operation.Arguments)
			if err != nil {
				return err
			}
			if policy != nil && (p.Evidence != policy.Evidence || p.Calibration != policy.Calibration || p.Origins != policy.Origins) {
				return fmt.Errorf("pin one evidence policy on both exits")
			}
			policy = &p
		case contracts.ApplyActionResult:
			updates[s.On.Succeeded.NextStage] = s
		}
	}
	if policy == nil || policy.Evidence == "" {
		return nil
	}
	for name, s := range w.Stages {
		if s.Operation == nil || s.Operation.Ref != contracts.SelectAction {
			continue
		}
		in := s.Context.Artifacts
		if name == w.EntryStage {
			if s.ActionGate == nil || in["state"].Namespace != "inputs" {
				return fmt.Errorf("coverage requires an initial input")
			}
		} else {
			update := updates[name]
			slot := update.Result.Artifacts["state"].From
			if slot == nil || slot.Namespace != in["state"].Namespace || slot.Name != in["state"].Name || update.Context.Artifacts["source"] != in["source"] || !update.Context.Artifacts["decision"].Required {
				return fmt.Errorf("coverage requires the immediately updated state and source")
			}
		}
		if s.ActionGate == nil {
			finishes++
			if s.On.Succeeded.Kind != TransitionSucceed || len(s.WorkflowOutputs) == 0 {
				return fmt.Errorf("publish the final coverage decision")
			}
			continue
		}
		choices++
		decision := s.Result.Artifacts["decision"].From
		stop := w.Stages[s.ResultGate.NextStage]
		source := stop.Context.Artifacts["source"]
		if stop.Operation == nil || stop.Operation.Ref != contracts.ArtifactCopyOperation || stop.On.Succeeded.Kind != TransitionSucceed || len(stop.WorkflowOutputs) == 0 ||
			decision == nil || decision.Namespace != source.Namespace || decision.Name != source.Name {
			return fmt.Errorf("publish the unmodified coverage decision on stop")
		}
	}
	if choices < 1 || choices > 16 || finishes != 1 || len(updates) != choices {
		return fmt.Errorf("coverage requires a complete research cycle")
	}
	return nil
}

// Reject disconnected and substituted inputs before admitting a paid
// branch. The operation also checks the actual path and exact revisions.
func boundResearchUpdate(w ResolvedWorkflow, name string, update ResolvedStage) bool {
	in := update.Context.Artifacts
	matches := func(key string, slot ArtifactSlot) bool {
		return slot.From != nil && in[key].Namespace == slot.From.Namespace && in[key].Name == slot.From.Name
	}
	for _, s := range w.Stages {
		if s.Operation == nil {
			continue
		}
		switch s.Operation.Ref {
		case contracts.ComparePredictions:
			if in["selection"].Required && s.On.Succeeded.NextStage == name && matches("comparison", s.Result.Artifacts["comparison"]) &&
				s.Context.Artifacts["selection"] == in["selection"] && s.Context.Artifacts["tree"] == in["tree"] {
				return true
			}
		case contracts.SelectAction:
			if s.ActionGate == nil || !matches("decision", s.Result.Artifacts["decision"]) ||
				in["state"] != s.Context.Artifacts["state"] || in["source"] != s.Context.Artifacts["source"] {
				continue
			}
			for _, a := range s.ActionGate.Choices {
				cursor := a.NextStage
				for range 9 {
					branch, ok := w.Stages[cursor]
					if !ok {
						break
					}
					if branch.On.Succeeded.NextStage == name && branch.Operation != nil && branch.Operation.Ref == contracts.ArtifactCopyOperation && matches("result", branch.Result.Artifacts["copied"]) {
						return true
					}
					cursor = branch.On.Succeeded.NextStage
				}
			}
		}
	}
	return false
}
