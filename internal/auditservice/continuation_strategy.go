package auditservice

import (
	"slices"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// Keep the idle decision ahead of input preparation. With no new work even
// a depleted budget is ordinary completion, and history alone cannot trigger.
func continuationStop(audit auditstore.Audit, sources auditstore.ContinuationSources) *auditstore.TaskIntakeResult {
	if len(sources.New) == 0 {
		return &auditstore.TaskIntakeResult{Complete: true}
	}
	if auditstore.RemainingTaskCapacity(audit) == 0 || audit.ReservedRunCount >= audit.Limits.MaxSubmittedRuns {
		return &auditstore.TaskIntakeResult{Complete: true, GapCode: "task-budget-exhausted"}
	}
	return nil
}

type continuationDecision struct {
	ids     []string
	results []auditcontract.Material
	through int
}

// selectContinuation applies the pinned input policy to eligible observations.
// The caller has already checked new work and Task/Run capacity, before any
// input reads. An empty selection here means material capacity was exhausted.
// Only admission can commit through, which excludes all replayed history.
func selectContinuation(sources auditstore.ContinuationSources, wantsResults bool, base *contracts.MaterialBudget) (continuationDecision, error) {
	if wantsResults {
		empty, err := strictjson.Canonical(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{}})
		if err != nil {
			return continuationDecision{}, err
		}
		if base.CheckSetDocumentBytes(int64(len(empty))) != nil {
			return continuationDecision{}, nil
		}
	}
	// Do not mutate the caller's cumulative budget. The set document byte
	// ceiling stays with the original budget, which already includes inputs.
	var budget contracts.MaterialBudget
	if wantsResults {
		for _, material := range base.Materials() {
			if err := budget.Add(material); err != nil {
				return continuationDecision{}, err
			}
		}
	}
	chosen := []auditstore.ContinuationSource{}
	results := []auditcontract.Material{}
	resultKeys := map[string]bool{}
	selectSource := func(source auditstore.ContinuationSource) (bool, error) {
		if len(chosen) == contracts.MaxSelectedMaterials {
			return false, nil
		}
		if wantsResults && source.Result != nil && !resultKeys[contracts.MaterialKey(*source.Result)] {
			preview, err := strictjson.Canonical(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: append(results, *source.Result)})
			if err != nil {
				return false, err
			}
			if base.CheckSetDocumentBytes(int64(len(preview))) != nil {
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
			return continuationDecision{}, err
		}
		if !ok {
			break
		}
	}
	if len(chosen) == 0 {
		return continuationDecision{}, nil
	}
	// Only the accepted new prefix advances the trigger. Older observations use
	// spare capacity, newest first, and cannot starve newly settled work.
	through := chosen[len(chosen)-1].Ordinal
	if wantsResults {
		for i := len(sources.Previous) - 1; i >= 0; i-- {
			ok, err := selectSource(sources.Previous[i])
			if err != nil {
				return continuationDecision{}, err
			}
			if !ok {
				break
			}
		}
	}
	slices.SortFunc(chosen, func(a, b auditstore.ContinuationSource) int { return a.Ordinal - b.Ordinal })
	ids := make([]string, 0, len(chosen))
	for _, source := range chosen {
		ids = append(ids, source.TaskID)
	}
	return continuationDecision{ids: ids, results: results, through: through}, nil
}
