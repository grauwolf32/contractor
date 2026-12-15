package reporting

import (
	"math/big"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// TokenObservation contains known usage for a phase or shared model. Missing
// values remain distinct from measured zero, independently of pricing.
type TokenObservation struct {
	Cache   *CachePart `json:"cache,omitempty"`
	Model   string     `json:"model,omitempty"`
	Input   *int64     `json:"input,omitempty"`
	Output  *int64     `json:"output,omitempty"`
	Total   *int64     `json:"total,omitempty"`
	Partial bool       `json:"partial,omitempty"`
}

type TokenContribution struct {
	// A complete model-free report covers a slot even with no phase rows.
	CacheTracked bool               `json:"cacheTracked,omitempty"`
	Groups       []TokenObservation `json:"groups" strictjson:"required"`
}

func (p WorkerModelPhases) usage(phase string) WorkerModelUsage {
	switch phase {
	case "main":
		return p.Main
	case "finalization":
		return p.Finalization
	case "compaction":
		return p.Compaction
	case "summarization":
		return p.Summarization
	}
	return WorkerModelUsage{}
}

func (u WorkerModelUsage) observation(model string) TokenObservation {
	// A numeric zero in a phase with only missing bundles may be a placeholder.
	counter := func(n uint64) *int64 {
		if n == 0 && u.TokenUsageUnavailable == u.ModelCalls {
			return nil
		}
		v := int64(n)
		return &v
	}
	return TokenObservation{Model: model, Input: counter(u.InputTokens), Output: counter(u.OutputTokens), Total: counter(u.TotalTokens), Partial: u.TokenUsageUnavailable != 0}
}

// TokenContribution uses phase counters as a partition of direct usage only
// when they reconcile with the primary measurements. In particular, never
// guess a model from a price group, and never add the summarizer twice.
func (m ExecutionMetrics) TokenContribution() *TokenContribution {
	result := &TokenContribution{CacheTracked: m.ModelCalls != nil || m.Summarizer != nil, Groups: []TokenObservation{}}
	var direct WorkerModelUsage
	if m.ModelPhases != nil {
		for _, phase := range []string{"main", "compaction", "finalization"} {
			p := m.ModelPhases.usage(phase)
			if p.ModelCalls == 0 {
				continue
			}
			direct.ModelCalls += p.ModelCalls
			direct.TokenUsageUnavailable += p.TokenUsageUnavailable
			direct.InputTokens += p.InputTokens
			direct.OutputTokens += p.OutputTokens
			direct.TotalTokens += p.TotalTokens
			obs := p.observation(m.PhaseModels[phase])
			obs.Cache = m.cachePart(p.ModelCalls, phase)
			result.Groups = append(result.Groups, obs)
		}
	}
	value := func(n *int64) uint64 {
		if n != nil {
			return uint64(*n)
		}
		return 0
	}
	// Attribution and measurement are independent. An empty Model already
	// marks the Spend row as unattributed without blocking budget settlement.
	if direct.ModelCalls != value(m.ModelCalls) || direct.InputTokens != value(m.InputTokens) ||
		direct.OutputTokens != value(m.OutputTokens) || direct.TotalTokens != value(m.TotalTokens) ||
		(direct.ModelCalls > 0 && direct.TokenUsageUnavailable == 0 && (m.InputTokens == nil || m.OutputTokens == nil || m.TotalTokens == nil)) {
		// Do not split unreconciled measurements across models.
		var cache *CachePart
		if calls := value(m.ModelCalls); calls > 0 {
			cache = &CachePart{Calls: calls}
			if direct.ModelCalls == calls && direct.InputTokens == value(m.InputTokens) {
				cache = m.cachePart(calls, "main", "compaction", "finalization")
			}
		}
		result.Groups = []TokenObservation{{Cache: cache, Input: m.InputTokens, Output: m.OutputTokens, Total: m.TotalTokens, Partial: true}}
	} else if len(result.Groups) == 1 || direct.TokenUsageUnavailable == direct.ModelCalls && sameDirectModel(result.Groups) {
		// When every bundle is partial, phase zeros have no presence bit.
		// The direct counters establish presence once for the shared model.
		result.Groups = []TokenObservation{{
			Cache: m.cachePart(direct.ModelCalls, "main", "compaction", "finalization"),
			Model: result.Groups[0].Model, Input: m.InputTokens, Output: m.OutputTokens,
			Total: m.TotalTokens, Partial: direct.TokenUsageUnavailable != 0,
		}}
	} else if direct.ModelCalls > 0 && direct.TokenUsageUnavailable == direct.ModelCalls {
		// With distinct models the direct counters can establish a measured
		// zero only for the Run. Preserve it once in the unattributed bucket.
		// Positive subtotals are already partitioned across the phases.
		zero := func(n *int64) *int64 {
			if n != nil && *n == 0 {
				return n
			}
			return nil
		}
		z := TokenObservation{Input: zero(m.InputTokens), Output: zero(m.OutputTokens), Total: zero(m.TotalTokens), Partial: true}
		if z.Input != nil || z.Output != nil || z.Total != nil {
			result.Groups = append(result.Groups, z)
		}
	} else if direct.ModelCalls == 0 && m.ModelCalls == nil {
		if m.InputTokens == nil && m.OutputTokens == nil && m.TotalTokens == nil && m.Summarizer == nil {
			return nil
		}
		result.Groups = append(result.Groups, TokenObservation{Input: m.InputTokens, Output: m.OutputTokens, Total: m.TotalTokens, Partial: true})
	}
	if s := m.Summarizer; s != nil && s.ModelCalls > 0 {
		summary := WorkerModelUsage{ModelCalls: s.ModelCalls, InputTokens: s.InputTokens, OutputTokens: s.OutputTokens, TotalTokens: s.TotalTokens, TokenUsageUnavailable: s.TokenUsageUnavailable}
		model := ""
		if m.ModelPhases != nil {
			p := m.ModelPhases.Summarization
			p.DurationMS = nil
			if p == summary {
				model = m.PhaseModels["summarization"]
			}
		}
		obs := summary.observation(model)
		obs.Cache = &CachePart{Calls: s.ModelCalls}
		if m.ModelPhases != nil && m.ModelPhases.Summarization.ModelCalls == s.ModelCalls && m.ModelPhases.Summarization.InputTokens == s.InputTokens {
			obs.Cache = m.cachePart(s.ModelCalls, "summarization")
		}
		result.Groups = append(result.Groups, obs)
	}
	return result
}

func sameDirectModel(groups []TokenObservation) bool {
	if len(groups) == 0 {
		return false
	}
	for _, group := range groups[1:] {
		if group.Model != groups[0].Model {
			return false
		}
	}
	return true
}

func (g TokenObservation) unattributedZero() bool {
	return g.Model == "" && g.Partial && (g.Input != nil || g.Output != nil || g.Total != nil) &&
		(g.Input == nil || *g.Input == 0) && (g.Output == nil || *g.Output == 0) && (g.Total == nil || *g.Total == 0)
}

func (c *TokenContribution) validate() error {
	if c == nil {
		return nil
	}
	// Up to three direct phases, an optional direct zero and one summarizer.
	// Only the extra zero may extend the four-phase bound.
	if c.Groups == nil || len(c.Groups) > 5 || len(c.Groups) == 5 && !c.Groups[3].unattributedZero() {
		return contracts.Invalidf("invalid number of token phases")
	}
	for _, g := range c.Groups {
		if p := g.Cache; p != nil && (!c.CacheTracked || p.Calls == 0 || p.Calls > contracts.MaxExactInteger || p.Hits > p.Calls ||
			p.Hits > p.CachedInputTokens || (p.Hits == 0) != (p.CachedInputTokens == 0) ||
			p.CachedInputTokens > 0 && (g.Input == nil || p.CachedInputTokens > uint64(*g.Input))) {
			return contracts.Invalidf("invalid cache observation")
		}
		if g.Model != "" && !ValidModelName(g.Model) {
			return contracts.Invalidf("invalid token model")
		}
		for _, n := range []*int64{g.Input, g.Output, g.Total} {
			if (n == nil && !g.Partial) || (n != nil && !metricIntegerInRange(*n)) {
				return contracts.Invalidf("invalid observed tokens")
			}
		}
	}
	return nil
}

// ModelTokenTotals counts contributors as well as tokens so replacing a
// partial receipt can remove the last known value without fabricating a zero.
type ModelTokenTotals struct {
	Missing string                `json:"missing" strictjson:"required"`
	Groups  map[string]TokenGroup `json:"groups" strictjson:"required"`
}
type TokenGroup struct {
	Cache   *CacheTotals `json:"cache,omitempty"`
	Parts   string       `json:"parts" strictjson:"required"`
	Partial string       `json:"partial" strictjson:"required"`
	Input   TokenCounter `json:"input" strictjson:"required"`
	Output  TokenCounter `json:"output" strictjson:"required"`
	Total   TokenCounter `json:"total" strictjson:"required"`
}
type TokenCounter struct {
	Value string `json:"value" strictjson:"required"`
	Known string `json:"known" strictjson:"required"`
}

const maxNamedModels = 64

func (t *ModelTokenTotals) validate(reports string) error {
	if t == nil {
		return nil
	}
	if !costCounter.MatchString(t.Missing) || intValue(t.Missing).Cmp(intValue(reports)) > 0 || t.Groups == nil || len(t.Groups) > maxNamedModels+2 {
		return contracts.Invalidf("invalid model token totals")
	}
	named := 0
	for key, g := range t.Groups {
		if key != "other" && key != "unattributed" {
			name, ok := strings.CutPrefix(key, "model:")
			if !ok || !ValidModelName(name) {
				return contracts.Invalidf("invalid model token identifier")
			}
			named++
		}
		if !costCounter.MatchString(g.Parts) || !costCounter.MatchString(g.Partial) || intValue(g.Partial).Cmp(intValue(g.Parts)) > 0 {
			return contracts.Invalidf("invalid model token coverage")
		}
		if err := g.Cache.validate(g.Parts); err != nil {
			return err
		}
		for _, c := range []TokenCounter{g.Input, g.Output, g.Total} {
			if !costCounter.MatchString(c.Value) || !costCounter.MatchString(c.Known) || intValue(c.Known).Cmp(intValue(g.Parts)) > 0 || (c.Known == "0" && c.Value != "0") {
				return contracts.Invalidf("invalid model token counter")
			}
		}
	}
	if named > maxNamedModels {
		return contracts.Invalidf("too many model token groups")
	}
	return nil
}

func (t *ModelTokenTotals) apply(c *CostContribution, sign int64) error {
	if c == nil {
		return nil
	}
	change := func(dst *string, n int64) error { return changeCostNumber(dst, big.NewInt(n*sign), false) }
	if !c.Complete || c.Usage == nil {
		if err := change(&t.Missing, 1); err != nil {
			return err
		}
	}
	if c.Usage == nil {
		return nil
	}
	for _, u := range c.Usage.Groups {
		key := "model:" + u.Model
		if u.Model == "" {
			key = "unattributed"
		} else if _, ok := t.Groups[key]; !ok {
			named := len(t.Groups)
			for _, k := range []string{"other", "unattributed"} {
				if _, found := t.Groups[k]; found {
					named--
				}
			}
			if named >= maxNamedModels {
				key = "other"
			}
		}
		g, ok := t.Groups[key]
		if !ok {
			zero := TokenCounter{"0", "0"}
			g = TokenGroup{Parts: "0", Partial: "0", Input: zero, Output: zero, Total: zero}
		}
		if u.Cache != nil {
			if err := applyCache(&g.Cache, []TokenObservation{u}, c.Complete, sign); err != nil {
				return err
			}
		}
		if err := change(&g.Parts, 1); err != nil {
			return err
		}
		if u.Partial || !c.Complete || u.Model == "" {
			if err := change(&g.Partial, 1); err != nil {
				return err
			}
		}
		for _, pair := range []struct {
			counter *TokenCounter
			n       *int64
		}{{&g.Input, u.Input}, {&g.Output, u.Output}, {&g.Total, u.Total}} {
			if pair.n == nil {
				continue
			}
			if err := change(&pair.counter.Known, 1); err != nil {
				return err
			}
			if err := change(&pair.counter.Value, *pair.n); err != nil {
				return err
			}
		}
		// Keep the 64 slots stable, including empty ones, so later subtraction
		// always finds the same bucket even after the overflow bucket is used.
		t.Groups[key] = g
	}
	return nil
}
