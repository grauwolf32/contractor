package evalstore

import (
	"context"

	"github.com/grauwolf32/contractor/internal/evaldomain"
)

type Spend struct {
	Amount     *string `json:"amount"`
	Coverage   string  `json:"coverage"`
	Basis      string  `json:"basis"`
	Executions int     `json:"executions"`
	Priced     int     `json:"priced"`
	Pending    bool    `json:"pending"`
}

type ExperimentCost struct {
	Total    Spend            `json:"total"`
	Variants map[string]Spend `json:"variants"`
}

func (s *Store) ExperimentCost(ctx context.Context, owner, id string) (ExperimentCost, error) {
	result := ExperimentCost{Variants: map[string]Spend{}}
	rows, err := s.db.Query(ctx, evalCostSQL, owner, id)
	if err != nil {
		return result, err
	}
	defer rows.Close()
	found := false
	for rows.Next() {
		var variant *string
		var v Spend
		var gaps, reported, estimated bool
		if err := rows.Scan(&variant, &v.Executions, &v.Priced, &v.Amount, &gaps, &v.Pending, &reported, &estimated); err != nil {
			return result, err
		}
		switch {
		case v.Amount == nil:
			v.Coverage = "unavailable"
		case gaps:
			v.Coverage = "partial"
		case v.Pending:
			v.Coverage = "pending"
		default:
			v.Coverage = "complete"
		}
		switch {
		case reported && estimated:
			v.Basis = "mixed"
		case reported:
			v.Basis = "reported"
		case estimated:
			v.Basis = "estimated"
		default:
			v.Basis = "none"
		}
		if variant == nil {
			result.Total = v
			found = true
		} else {
			result.Variants[*variant] = v
		}
	}
	if err := rows.Err(); err != nil {
		return result, err
	}
	if !found {
		return result, evaldomain.Failure("eval_not_found")
	}
	return result, nil
}
