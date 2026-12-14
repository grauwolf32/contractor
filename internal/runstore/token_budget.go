package runstore

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// This state is kept in the Run row under the same lock as llm_cost. The
// known debit is derived from its bounded per-model totals, never accumulated
// again from an attempt summary. A nil budget means the Run did not opt in.
type runTokenBudget struct {
	Limit     int64 `json:"limit" strictjson:"required"`
	Protected int64 `json:"protected" strictjson:"required"`
	Held      int64 `json:"held" strictjson:"required"`
	Uncertain int64 `json:"uncertain" strictjson:"required"`
	Overrun   bool  `json:"overrun" strictjson:"required"`
}

type participantReservation struct {
	Tokens       int64 `json:"tokens" strictjson:"required"`
	Verification bool  `json:"verification" strictjson:"required"`
}

func (b runTokenBudget) validate() error {
	if b.Limit < 0 || b.Limit > exactinteger.Max || b.Protected < 0 || b.Protected > b.Limit ||
		b.Held < 0 || b.Held > b.Limit || b.Uncertain < 0 {
		return invalidf("invalid Run token budget")
	}
	return nil
}

func (p CreateRunParams) initialTokenBudget() ([]byte, error) {
	if p.MaxTotalTokens == nil {
		if p.VerificationReserve != 0 {
			return nil, invalidf("verification reserve requires a Run token budget")
		}
		return nil, nil
	}
	b := runTokenBudget{Limit: *p.MaxTotalTokens, Protected: p.VerificationReserve}
	if err := b.validate(); err != nil {
		return nil, err
	}
	return json.Marshal(b)
}

// New participants can reserve concurrently while earlier ones are pending.
// A delivered report with an unknown charge blocks further paid admission.
// The original totals retain the full amount even on overrun.
func (b runTokenBudget) available(total reporting.LLMCostTotals, verification bool) (int64, error) {
	if err := b.validate(); err != nil {
		return 0, err
	}
	if b.Overrun || b.Uncertain != 0 || total.HistoricalGap {
		return 0, nil
	}
	left := b.Limit - b.Held
	if !verification {
		left = max(0, left-b.Protected)
	}
	if total.Usage == nil {
		if total.Reports != "0" {
			return 0, invalidf("missing Run token totals")
		}
		return left, nil
	}
	for _, g := range total.Usage.Groups {
		known, ok := new(big.Int).SetString(g.Total.Value, 10)
		if !ok || known.Sign() < 0 {
			return 0, invalidf("invalid Run token total")
		}
		if !known.IsInt64() || known.Int64() >= left {
			return 0, nil
		}
		left -= known.Int64()
	}
	return left, nil
}

// An unknown report still contributes its measured lower bound to llm_cost.
// Only the unconfirmed remainder of its reservation is outstanding.
func (r participantReservation) exposure(c *reporting.CostContribution) (held, uncertain int64, overrun bool) {
	if c == nil || c.ReportID == "" {
		return r.Tokens, 0, false
	}
	if r.Tokens == 0 && c.Complete && c.ModelCalls == 0 && c.Usage == nil {
		// A final report from a model-free participant confirms no calls.
		return 0, 0, false
	}
	known := int64(0)
	if !c.Complete || c.Usage == nil || (len(c.Usage.Groups) == 0 && c.ModelCalls > 0) {
		uncertain = 1
	}
	if c.Usage != nil {
		// At most four validated exact-integer groups fit in int64.
		for _, g := range c.Usage.Groups {
			if g.Partial || g.Total == nil {
				uncertain = 1
			}
			if g.Total != nil {
				known += *g.Total
			}
		}
	}
	if uncertain != 0 {
		held = max(0, r.Tokens-known)
	}
	return held, uncertain, known > r.Tokens
}

// applyTokenReservation is called after the existing report replay decision,
// before writing either receipt. All changes commit or roll back together.
func applyTokenReservation(raw, prior, total []byte, p LLMCostReport, old *reporting.CostContribution, changed, active bool) ([]byte, []byte, error) {
	if len(raw) == 0 {
		if len(prior) != 0 || p.ReserveTokens != nil || p.Verification {
			return nil, nil, invalidf("token reservation requires a Run budget")
		}
		return nil, nil, nil
	}
	var b runTokenBudget
	if err := strictjson.DecodeNonNull(raw, &b); err != nil {
		return nil, nil, err
	}
	if err := b.validate(); err != nil {
		return nil, nil, err
	}
	// Placement registers an expected Worker before admission. Planner
	// registration follows admission and must reuse the existing hold.
	if p.ReserveTokens == nil && !p.Verification && p.Contribution.ReportID == "" {
		if len(prior) == 0 && p.AllocationID != "" && active {
			return raw, nil, nil
		}
		if len(prior) > 0 {
			var held participantReservation
			if err := strictjson.DecodeNonNull(prior, &held); err != nil {
				return nil, nil, err
			}
			if held.Tokens < 0 || held.Tokens > b.Limit {
				return nil, nil, invalidf("invalid participant hold")
			}
			return raw, prior, nil
		}
		return nil, nil, invalidf("missing participant token reservation")
	}
	var r participantReservation
	if old == nil && len(prior) == 0 {
		if p.ReserveTokens == nil || p.Contribution.ReportID != "" || !active {
			return nil, nil, invalidf("expected an active Run and initial token reservation")
		}
		r = participantReservation{Tokens: *p.ReserveTokens, Verification: p.Verification}
		if r.Tokens < 0 || r.Tokens > exactinteger.Max {
			return nil, nil, invalidf("invalid token reservation")
		}
		totals, err := reporting.DecodeLLMCostTotals(total)
		if err != nil {
			return nil, nil, err
		}
		left, err := b.available(totals, r.Verification)
		if err != nil {
			return nil, nil, err
		}
		if r.Tokens > left {
			return nil, nil, fmt.Errorf("%w: insufficient Run tokens", ErrConflict)
		}
		b.Held += r.Tokens
	} else {
		if len(prior) == 0 && p.AllocationID != "" && old != nil && old.ReportID == "" && p.Contribution.ReportID != "" {
			// Cancellation or refusal before admission. Treat an unexpected
			// positive report as an overrun of the zero grant.
			r = participantReservation{}
		} else if err := strictjson.DecodeNonNull(prior, &r); err != nil {
			return nil, nil, err
		}
		if r.Tokens < 0 || r.Tokens > b.Limit {
			return nil, nil, invalidf("invalid stored token reservation")
		}
		if p.Contribution.ReportID == "" {
			if p.ReserveTokens == nil || *p.ReserveTokens != r.Tokens || p.Verification != r.Verification {
				return nil, nil, fmt.Errorf("%w: different token reservation", ErrConflict)
			}
		} else if p.ReserveTokens != nil || p.Verification {
			return nil, nil, invalidf("a settlement cannot request tokens")
		}
		if !changed {
			return raw, prior, nil
		}
		held, unknown, _ := r.exposure(old)
		nextHeld, nextUnknown, overrun := r.exposure(&p.Contribution)
		if b.Held < held || b.Uncertain < unknown || b.Uncertain-unknown > math.MaxInt64-nextUnknown {
			return nil, nil, invalidf("inconsistent outstanding token reservation")
		}
		b.Held = b.Held - held + nextHeld
		b.Uncertain = b.Uncertain - unknown + nextUnknown
		b.Overrun = b.Overrun || overrun
	}
	if err := b.validate(); err != nil {
		return nil, nil, err
	}
	budget, err := json.Marshal(b)
	if err != nil {
		return nil, nil, err
	}
	reservation, err := json.Marshal(r)
	return budget, reservation, err
}

func projectTokenBalance(raw []byte, total reporting.LLMCostTotals) (*reporting.RunTokenBalance, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	var b runTokenBudget
	if err := strictjson.DecodeNonNull(raw, &b); err != nil {
		return nil, err
	}
	left, err := b.available(total, true)
	if err != nil {
		return nil, err
	}
	spent := new(big.Int)
	if total.Usage != nil {
		for _, g := range total.Usage.Groups {
			n, ok := new(big.Int).SetString(g.Total.Value, 10)
			if !ok || n.Sign() < 0 {
				return nil, invalidf("invalid Run token subtotal")
			}
			spent.Add(spent, n)
		}
	}
	return &reporting.RunTokenBalance{Version: 1, MaxTotalTokens: b.Limit, VerificationReserve: b.Protected,
		Spent: spent.String(), Held: b.Held, Available: left, AvailableForGeneration: max(0, left-b.Protected),
		Uncertain: b.Uncertain > 0 || total.HistoricalGap, Overrun: b.Overrun}, nil
}
