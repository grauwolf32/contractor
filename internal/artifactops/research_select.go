package artifactops

import (
	"cmp"
	"errors"
	"regexp"
	"slices"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// MaxResearchBytes also bounds the descriptor before any payload read.
const MaxResearchBytes = 32 << 10

var researchID = regexp.MustCompile(contracts.ResearchIDPattern)
var errResearch = errors.New("invalid research proposal or selection policy")

const maxObservations = 8

func validMeasurement(value int) bool { return value >= 0 && value <= 1_000_000 }

type proposalSet struct {
	Schema       string        `json:"schema" strictjson:"required"`
	Hypotheses   []string      `json:"hypotheses" strictjson:"required"`
	Observations []observation `json:"observations" strictjson:"required"`
	Checks       []forecast    `json:"checks" strictjson:"required"`
}

type observation struct {
	ID          string `json:"id" strictjson:"required"`
	Predictions []int  `json:"predictions" strictjson:"required"`
	Observed    int    `json:"observed" strictjson:"required"`
}

type forecast struct {
	ID          string `json:"id" strictjson:"required"`
	Predictions []int  `json:"predictions" strictjson:"required"`
}

type hypothesisRank struct {
	ID            string `json:"id" strictjson:"required"`
	Disagreements int    `json:"disagreements" strictjson:"required"`
	column        int
}

type probeDecision struct {
	Schema   string           `json:"schema" strictjson:"required"`
	Strategy string           `json:"strategy" strictjson:"required"`
	Kind     string           `json:"kind" strictjson:"required"`
	Choice   string           `json:"choice,omitempty"`
	Reason   string           `json:"reason" strictjson:"required"`
	Rank     []hypothesisRank `json:"rank" strictjson:"required"`
}

func (p proposalSet) rank() ([]hypothesisRank, error) {
	n := len(p.Hypotheses)
	if p.Schema != "contractor.research.proposals.v1" || n < 2 || n > 4 || len(p.Observations) > maxObservations || len(p.Checks) > 16 {
		return nil, errResearch
	}
	rank := make([]hypothesisRank, n)
	for i, id := range p.Hypotheses {
		if !researchID.MatchString(id) || slices.Contains(p.Hypotheses[:i], id) {
			return nil, errResearch
		}
		rank[i] = hypothesisRank{ID: id, column: i}
	}
	valid := func(id string, values []int) bool {
		return researchID.MatchString(id) && len(values) == n && !slices.ContainsFunc(values, func(v int) bool { return !validMeasurement(v) })
	}
	seen := map[string]observation{}
	for _, o := range p.Observations {
		if !valid(o.ID, o.Predictions) || !validMeasurement(o.Observed) {
			return nil, errResearch
		}
		if prev, ok := seen[o.ID]; ok {
			if prev.Observed != o.Observed || !slices.Equal(prev.Predictions, o.Predictions) {
				return nil, errResearch
			}
			continue
		}
		seen[o.ID] = o
		for i, v := range o.Predictions {
			if v != o.Observed {
				rank[i].Disagreements++
			}
		}
	}
	for _, q := range p.Checks {
		if _, ok := seen[q.ID]; ok || !valid(q.ID, q.Predictions) {
			return nil, errResearch
		}
		seen[q.ID] = observation{}
	}
	slices.SortFunc(rank, func(a, b hypothesisRank) int {
		return cmp.Or(cmp.Compare(a.Disagreements, b.Disagreements), cmp.Compare(a.ID, b.ID))
	})
	return rank, nil
}

// The hypotheses in the artifact are fixed for this turn. A candidate check
// may only partition these columns. Its actual outcome is unavailable.
func scoreForecast(reason string, rank []hypothesisRank, v []int) (primary, secondary int) {
	top, second := rank[0], rank[1]
	switch reason {
	case "verify_top_two":
		if v[top.column] != v[second.column] {
			primary = 1
		}
	case "challenge_leader":
		contrary := map[int]int{}
		for _, value := range v {
			if value != v[top.column] {
				contrary[value]++
				primary = max(primary, contrary[value])
				secondary++
			}
		}
	case "separate_contenders":
		for i, a := range rank {
			for _, b := range rank[i+1:] {
				if v[a.column] != v[b.column] {
					secondary++
					// Rank is ascending, so a is also within the cutoff.
					if b.Disagreements <= second.Disagreements {
						primary++
					}
				}
			}
		}
	}
	return primary, secondary
}

// SelectResearch selects a single proposed observation without executing it.
func SelectResearch(data []byte, strategy string) ([]byte, error) {
	var p proposalSet
	if !decodeResearch(data, &p) {
		return nil, errResearch
	}
	return p.selectCheck(strategy)
}

// Selection and observation replay use the same validated fixed pool.
func (p proposalSet) selectCheck(strategy string) ([]byte, error) {
	if !contracts.ValidResearchStrategy(strategy) {
		return nil, errResearch
	}
	rank, err := p.rank()
	if err != nil {
		return nil, err
	}
	d := probeDecision{Schema: "contractor.research.decision.v1", Strategy: strategy, Kind: "stop", Reason: "exhausted", Rank: rank}
	reason := "separate_contenders"
	if strategy == "explore_verify" {
		reason = "verify_top_two"
	} else if strategy == "falsification" || (strategy == "adaptive" && rank[0].Disagreements < rank[1].Disagreements) {
		reason = "challenge_leader"
	}
	if len(p.Checks) > 0 {
		d.Reason = "no_discriminator"
	}
	best, other := -1, -1
	for _, q := range p.Checks {
		v := q.Predictions
		if !slices.ContainsFunc(v, func(value int) bool { return value != v[0] }) {
			continue
		}
		a, b := scoreForecast(reason, rank, v)
		if a > best || (a == best && b > other) {
			d.Kind, d.Choice, d.Reason = "observe", q.ID, reason
			best, other = a, b
		}
	}
	return researchJSON(d)
}
