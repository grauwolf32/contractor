package resolved

import (
	"fmt"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// TokenBudget is the frozen accounting allowance of a single Run.
type TokenBudget struct {
	MaxTotalTokens      int64 `json:"maxTotalTokens" strictjson:"required"`
	VerificationReserve int64 `json:"verificationReserve" strictjson:"required"`
}

// TokenGrant allocates a Stage's share explicitly among participants.
// A model-free participant has no paid share. Compaction, finalization and
// summarization are included in the participant's amount.
type TokenGrant struct {
	Planner      int64            `json:"planner" yaml:"planner" strictjson:"required"`
	Agents       map[string]int64 `json:"agents" yaml:"agents" strictjson:"required"`
	Verification bool             `json:"verification" yaml:"verification" strictjson:"required"`
}

func (b *TokenBudget) validate() error {
	if b != nil && (b.MaxTotalTokens < 0 || b.MaxTotalTokens > contracts.MaxExactInteger || b.VerificationReserve < 0 || b.VerificationReserve > b.MaxTotalTokens) {
		return fmt.Errorf("invalid Workflow token allowance")
	}
	return nil
}

// TokenAmount checks the complete partition before any reservation is persisted.
func (stage ResolvedStage) TokenAmount() (int64, error) {
	g := stage.TokenGrant
	if g == nil {
		if !IsModelFreeStage(stage) {
			return 0, fmt.Errorf("modeled Planner requires a token grant")
		}
		for _, a := range stage.Agents {
			if !a.Template.IsToolWorker() {
				return 0, fmt.Errorf("modeled Worker requires a token grant")
			}
		}
		return 0, nil
	}
	if g.Agents == nil || g.Planner < 0 || g.Planner > contracts.MaxExactInteger || (g.Planner == 0) != IsModelFreeStage(stage) {
		return 0, fmt.Errorf("invalid Planner grant")
	}
	sum := g.Planner
	paid := 0
	for name, a := range stage.Agents {
		if a.Template.IsToolWorker() {
			continue
		}
		n := g.Agents[name]
		if n <= 0 || n > contracts.MaxExactInteger-sum {
			return 0, fmt.Errorf("invalid grant for Worker %q", name)
		}
		sum += n
		paid++
	}
	if paid != len(g.Agents) || sum == 0 {
		return 0, fmt.Errorf("token grant must name exactly the modeled participants")
	}
	return sum, nil
}
