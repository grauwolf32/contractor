package auditstrategy

import (
	"slices"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// A fresh local budget is consumed by this decision only. A gap occupies
// one observation slot but never becomes an invented material.
func selectRows(sources *Selection, budget *contracts.MaterialBudget) (Decision, error) {
	exhausted := Decision{Kind: "stop", Reason: "material-budget-exhausted"}
	if sources.WantsResults {
		empty, err := strictjson.Canonical(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{}})
		if err != nil {
			return Decision{}, err
		}
		if budget.CheckSetDocumentBytes(int64(len(empty))) != nil {
			return exhausted, nil
		}
	}
	chosen := []Observation{}
	results := []contracts.MaterialDescriptor{}
	resultKeys := map[string]bool{}
	selectSource := func(source Observation) (bool, error) {
		if len(chosen) == contracts.MaxSelectedMaterials {
			return false, nil
		}
		if sources.WantsResults && source.Result != nil && !resultKeys[contracts.MaterialKey(*source.Result)] {
			preview, err := strictjson.Canonical(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: append(results, *source.Result)})
			if err != nil {
				return false, err
			}
			if budget.CheckSetDocumentBytes(int64(len(preview))) != nil {
				return false, nil
			}
			if err := budget.Add(*source.Result); err != nil {
				return false, nil
			}
			results = append(results, *source.Result)
			resultKeys[contracts.MaterialKey(*source.Result)] = true
		}
		chosen = append(chosen, source)
		return true, nil
	}
	for _, source := range sources.New {
		ok, err := selectSource(source)
		if err != nil {
			return Decision{}, err
		}
		if !ok {
			break
		}
	}
	if len(chosen) == 0 {
		return exhausted, nil
	}
	// Only the accepted new prefix advances the trigger. Older observations use
	// spare capacity, newest first, and cannot starve newly settled work.
	through := chosen[len(chosen)-1].Ordinal
	if sources.WantsResults {
		for i := len(sources.Previous) - 1; i >= 0; i-- {
			ok, err := selectSource(sources.Previous[i])
			if err != nil {
				return Decision{}, err
			}
			if !ok {
				break
			}
		}
	}
	slices.SortFunc(chosen, func(a, b Observation) int { return a.Ordinal - b.Ordinal })
	ids := make([]string, 0, len(chosen))
	for _, source := range chosen {
		ids = append(ids, source.TaskID)
	}
	return Decision{Kind: "continue", IDs: ids, Results: results, Through: through}, nil
}
