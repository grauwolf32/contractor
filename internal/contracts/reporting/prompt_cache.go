package reporting

import (
	"math/big"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// CachePart counts logical responses. The input denominator is the owning
// observation's input, even when the provider did not send cache details.
type CachePart struct {
	Calls             uint64 `json:"calls" strictjson:"required"`
	Hits              uint64 `json:"hits" strictjson:"required"`
	CachedInputTokens uint64 `json:"cachedInputTokens" strictjson:"required"`
}

func (m ExecutionMetrics) cachePart(calls uint64, phases ...string) *CachePart {
	part := &CachePart{Calls: calls}
	for _, phase := range phases {
		h := m.PromptCache[phase]
		part.Hits += h.Hits
		part.CachedInputTokens += h.CachedInputTokens
	}
	return part
}

// CacheTotals shares its lifetime and receipt with the existing cost ledger.
// Covered counts complete observations (reports at parent scope, parts for
// a model). Missing receipts affect coverage even when they have no calls.
type CacheTotals struct {
	Covered           string `json:"covered" strictjson:"required"`
	Calls             string `json:"calls" strictjson:"required"`
	Hits              string `json:"hits" strictjson:"required"`
	InputTokens       string `json:"inputTokens" strictjson:"required"`
	CachedInputTokens string `json:"cachedInputTokens" strictjson:"required"`
}

type PromptCacheUsage struct {
	Coverage          string `json:"coverage"`
	Calls             string `json:"calls"`
	Hits              string `json:"hits"`
	InputTokens       string `json:"inputTokens"`
	CachedInputTokens string `json:"cachedInputTokens"`
}

func (t *CacheTotals) summary(reports string, gap bool) *PromptCacheUsage {
	if t == nil || t.Calls == "0" {
		return nil
	}
	coverage := "complete"
	if gap || t.Covered != reports {
		coverage = "partial"
	}
	return &PromptCacheUsage{Coverage: coverage, Calls: t.Calls, Hits: t.Hits, InputTokens: t.InputTokens, CachedInputTokens: t.CachedInputTokens}
}

func (t *CacheTotals) validate(parts string) error {
	if t == nil {
		return nil
	}
	for _, s := range []string{t.Covered, t.Calls, t.Hits, t.InputTokens, t.CachedInputTokens} {
		if !costCounter.MatchString(s) {
			return contracts.Invalidf("invalid prompt cache counter")
		}
	}
	if intValue(t.Covered).Cmp(intValue(parts)) > 0 || intValue(t.Hits).Cmp(intValue(t.Calls)) > 0 ||
		intValue(t.Hits).Cmp(intValue(t.CachedInputTokens)) > 0 || intValue(t.CachedInputTokens).Cmp(intValue(t.InputTokens)) > 0 ||
		(t.Hits == "0") != (t.CachedInputTokens == "0") || t.Calls == "0" && t.InputTokens != "0" {
		return contracts.Invalidf("inconsistent prompt cache totals")
	}
	return nil
}

// applyCache handles both a single model part and an entire report. Copy
// before changing a map entry so signed replacement cannot mutate a snapshot.
func applyCache(dst **CacheTotals, observations []TokenObservation, complete bool, sign int64) error {
	t := CacheTotals{"0", "0", "0", "0", "0"}
	if *dst != nil {
		t = **dst
	}
	change := func(s *string, n uint64) error { return changeCostNumber(s, big.NewInt(int64(n)*sign), false) }
	for _, o := range observations {
		// An extra unattributed zero carries no calls.
		p := o.Cache
		if p == nil {
			if !o.unattributedZero() {
				complete = false
			}
			continue
		}
		// A numeric subtotal can include only a subset of a phase's calls.
		if o.Partial {
			complete = false
		}
		if err := change(&t.Calls, p.Calls); err != nil {
			return err
		}
		if err := change(&t.Hits, p.Hits); err != nil {
			return err
		}
		if err := change(&t.CachedInputTokens, p.CachedInputTokens); err != nil {
			return err
		}
		if o.Input == nil {
			complete = false
		} else if err := change(&t.InputTokens, uint64(*o.Input)); err != nil {
			return err
		}
	}
	if complete {
		if err := change(&t.Covered, 1); err != nil {
			return err
		}
	}
	*dst = &t
	return nil
}
