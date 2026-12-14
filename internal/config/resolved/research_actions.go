package resolved

import (
	"fmt"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// The action table is the authority for eligibility. A state may offer
// targets from this table, but cannot select a Workflow or change its price.
func validateResearchActions(w ResolvedWorkflow, s ResolvedStage) error {
	g := s.ActionGate
	if s.Operation == nil || s.Operation.Ref != contracts.ResearchNext {
		if g != nil {
			for _, a := range g.Choices {
				if a.Kind != "" || a.Tokens != 0 {
					return fmt.Errorf("research action requires research-next")
				}
			}
		}
		return nil
	}
	p, err := contracts.ParseResearchPolicy(s.Operation.Arguments)
	if err != nil || w.TokenBudget == nil {
		return fmt.Errorf("research-next requires a pinned policy and Run token budget")
	}
	if p.Mode == "finish" {
		if g != nil || s.ResultGate != nil {
			return fmt.Errorf("finish cannot dispatch an action")
		}
		return nil
	}
	if g == nil || s.ResultGate == nil || s.ResultGate.Equals != "stop" || s.ResultGate.Field != "kind" || g.Artifact != "decision" || g.Field != "action" {
		return fmt.Errorf("research-next requires a decision call and stop exit")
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
			if !ok || i > 8 {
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
			if i == 8 || stage.On.Succeeded.Kind != TransitionNext {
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
