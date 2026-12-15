package artifactops

import (
	"cmp"
	"encoding/json"
	"math/big"
	"math/bits"
	"slices"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	maxTreeDepth = 6
	// MaxTreeQuestions bounds forecasts and selected measurements before deduplication.
	MaxTreeQuestions = 24
	factsSchema      = "contractor.research.facts.v1"
	evidenceSchema   = "contractor.research.evidence.v1"
)

type researchTree struct {
	Schema      string           `json:"schema" strictjson:"required"`
	Level       int              `json:"level" strictjson:"required"`
	Width       int              `json:"width" strictjson:"required"`
	TargetPPM   int              `json:"targetPpm" strictjson:"required"`
	Nodes       []treeNode       `json:"nodes" strictjson:"required"`
	Hypotheses  []string         `json:"hypotheses" strictjson:"required"`
	Constraints []forecast       `json:"constraints" strictjson:"required"`
	Sources     []forecastSource `json:"sources" strictjson:"required"`
}

type treeNode struct {
	ID     string  `json:"id" strictjson:"required"`
	Parent *string `json:"parent,omitempty"`
}

type forecastSource struct {
	ID     string     `json:"id" strictjson:"required"`
	Noise  int        `json:"noisePermille" strictjson:"required"`
	Flip   int        `json:"sharedFlipPermille" strictjson:"required"`
	Checks []forecast `json:"checks" strictjson:"required"`
}

type treeReadings struct {
	Schema     string        `json:"schema" strictjson:"required"`
	TreeDigest string        `json:"treeDigest" strictjson:"required"`
	Rows       []treeReading `json:"rows" strictjson:"required"`
}

type treeReading struct {
	ID       string `json:"id" strictjson:"required"`
	Observed int    `json:"observed" strictjson:"required"`
}

type frontierResult struct {
	Schema     string       `json:"schema"`
	TreeDigest string       `json:"treeDigest"`
	Kind       string       `json:"kind"`
	Classes    int          `json:"classes"`
	CoveredPPM int          `json:"coveredPpm"`
	Active     []string     `json:"active"`
	Rank       []branchRank `json:"rank"`
	Excluded   []string     `json:"excluded"`
}

type branchRank struct {
	ID         string   `json:"id"`
	Hypotheses []string `json:"hypotheses"`
	SupportPPM int      `json:"supportPpm"`
	classes    uint64
	mass       *big.Int
}

// ResearchFrontier reconstructs a bounded selection from the full frozen tree.
// No previous frontier, hidden answer or mutable Audit state is consulted.
func ResearchFrontier(tree, facts, evidence []byte) ([]byte, error) {
	p, branches, ok := parseResearchTree(tree)
	var hard, soft treeReadings
	if !ok || !decodeResearch(facts, &hard) || !decodeResearch(evidence, &soft) {
		return nil, errResearch
	}
	digest := contentdigest.Bytes(tree)
	if hard.Schema != factsSchema || soft.Schema != evidenceSchema ||
		hard.TreeDigest != digest || soft.TreeDigest != digest || len(hard.Rows) > MaxTreeQuestions || len(soft.Rows) > MaxTreeQuestions {
		return nil, errResearch
	}
	observations, ok := p.bind(hard, soft)
	if !ok {
		return nil, errResearch
	}
	result := p.frontier(digest, branches, observations)
	data, err := json.Marshal(result)
	if err != nil || len(data) > MaxResearchBytes {
		return nil, errResearch
	}
	return data, nil
}

func (p researchTree) validSettings() bool {
	return !(p.Width < 1 || p.Width > 4 || p.Level < 1 || p.Level > maxTreeDepth ||
		p.TargetPPM < 1 || p.TargetPPM > 1_000_000)
}

func parseResearchTree(data []byte) (researchTree, map[string]string, bool) {
	var p researchTree
	if !decodeResearch(data, &p) || p.Schema != "contractor.research.tree.v1" ||
		!p.validSettings() || len(p.Nodes) < 1 || len(p.Nodes) > 127 ||
		len(p.Hypotheses) < 1 || len(p.Hypotheses) > 64 || len(p.Sources) > MaxTreeQuestions {
		return p, nil, false
	}
	branches, ok := p.branches()
	return p, branches, ok
}

func decodeResearch(data []byte, target any) bool {
	return len(data) <= MaxResearchBytes && utf8.Valid(data) && strictjson.DecodeNonNull(data, target) == nil
}

// Validate every chain, including structural nodes without predictions. The
// height bound rejects cycles and bounds work even with forward references.
func (p researchTree) branches() (map[string]string, bool) {
	return p.branchMap(true)
}

func (p researchTree) branchMap(singleRoot bool) (map[string]string, bool) {
	parents := make(map[string]string, len(p.Nodes))
	roots := 0
	for _, n := range p.Nodes {
		if _, ok := parents[n.ID]; ok || !researchID.MatchString(n.ID) {
			return nil, false
		}
		if n.Parent == nil {
			roots++
			parents[n.ID] = ""
		} else {
			if !researchID.MatchString(*n.Parent) {
				return nil, false
			}
			parents[n.ID] = *n.Parent
		}
	}
	if singleRoot && roots != 1 {
		return nil, false
	}
	atLevel := make(map[string]string, len(parents))
	for id := range parents {
		path := make([]string, 0, maxTreeDepth+1)
		for cur := id; cur != ""; {
			parent, ok := parents[cur]
			if !ok || len(path) > maxTreeDepth {
				return nil, false
			}
			path = append(path, cur)
			cur = parent
		}
		atLevel[id] = path[max(0, len(path)-1-p.Level)]
	}
	for i, id := range p.Hypotheses {
		if atLevel[id] == "" || slices.Contains(p.Hypotheses[:i], id) {
			return nil, false
		}
	}
	return atLevel, true
}

// The tree fixes the channel of each question before any value is applied.
// An evidence producer cannot upgrade a soft reading to a constraint.
func (p researchTree) bind(hard, soft treeReadings) (map[string]int, bool) {
	kinds := map[string]bool{}
	add := func(rows []forecast, isFact bool) bool {
		if len(kinds)+len(rows) > MaxTreeQuestions {
			return false
		}
		for _, q := range rows {
			if _, exists := kinds[q.ID]; exists || !researchID.MatchString(q.ID) || len(q.Predictions) != len(p.Hypotheses) ||
				slices.ContainsFunc(q.Predictions, func(y int) bool { return y != 0 && y != 1 }) {
				return false
			}
			kinds[q.ID] = isFact
		}
		return true
	}
	if !add(p.Constraints, true) {
		return nil, false
	}
	sources := map[string]bool{}
	for _, s := range p.Sources {
		if !researchID.MatchString(s.ID) || sources[s.ID] || s.Noise < 1 || s.Noise >= 500 || s.Flip < 0 || s.Flip >= 500 ||
			len(s.Checks) == 0 || !add(s.Checks, false) {
			return nil, false
		}
		sources[s.ID] = true
	}
	if len(kinds) == 0 {
		return nil, false
	}
	values := map[string]int{}
	for i, doc := range []treeReadings{hard, soft} {
		for _, r := range doc.Rows {
			if fact, known := kinds[r.ID]; !known || fact != (i == 0) || r.Observed < 0 || r.Observed > 1 {
				return nil, false
			}
			if !recordReading(values, r.ID, r.Observed) {
				return nil, false
			}
		}
	}
	return values, true
}

// One latent flip affects all readings in this group. Marginalize it once.
// All columns share the same denominator, so integer numerators are exact.
func (s forecastSource) likelihood(column int, values map[string]int) *big.Int {
	ordinary, flipped := big.NewInt(int64(1000-s.Flip)), big.NewInt(int64(s.Flip))
	for _, q := range s.Checks {
		y, ok := values[q.ID]
		if !ok {
			continue
		}
		factor := s.Noise
		if y == q.Predictions[column] {
			factor = 1000 - factor
		}
		ordinary.Mul(ordinary, big.NewInt(int64(factor)))
		flipped.Mul(flipped, big.NewInt(int64(1000-factor)))
	}
	return ordinary.Add(ordinary, flipped)
}

func (p researchTree) frontier(digest string, branches map[string]string, values map[string]int) frontierResult {
	out := frontierResult{Schema: "contractor.research.frontier.v1", TreeDigest: digest, Kind: "expand", Active: []string{}, Rank: []branchRank{}, Excluded: []string{}}
	var weights []*big.Int
	out.Rank, out.Excluded, weights = p.candidateClasses(branches, values)
	if len(weights) > 0 {
		out.choose(weights, p.Width, p.TargetPPM)
	}
	return out
}

// Score equivalence classes before applying the caller's width and coverage
// target. Candidates with identical forecasts contribute mass only once.
func (p researchTree) candidateClasses(branches map[string]string, values map[string]int) ([]branchRank, []string, []*big.Int) {
	rank := []branchRank{}
	excluded := []string{}
	questions := slices.Clone(p.Constraints)
	for _, s := range p.Sources {
		questions = append(questions, s.Checks...)
	}
	byBranch := map[string]int{}
	signatures := map[uint32]uint64{}
	var weights []*big.Int
	for column, id := range p.Hypotheses {
		if slices.ContainsFunc(p.Constraints, func(q forecast) bool { y, ok := values[q.ID]; return ok && y != q.Predictions[column] }) {
			excluded = append(excluded, id)
			continue
		}
		// Equivalence includes future forecasts, never their hidden results.
		var signature uint32
		for _, q := range questions {
			signature = signature<<1 | uint32(q.Predictions[column])
		}
		bit, seen := signatures[signature]
		if !seen {
			bit = uint64(1) << len(weights)
			signatures[signature] = bit
			mass := big.NewInt(1)
			for _, s := range p.Sources {
				mass.Mul(mass, s.likelihood(column, values))
			}
			weights = append(weights, mass)
		}
		branch := branches[id]
		j, ok := byBranch[branch]
		if !ok {
			j = len(rank)
			byBranch[branch] = j
			rank = append(rank, branchRank{ID: branch})
		}
		b := &rank[j]
		b.Hypotheses = append(b.Hypotheses, id)
		b.classes |= bit
	}
	slices.Sort(excluded)
	return rank, excluded, weights
}

func (r *frontierResult) choose(weights []*big.Int, width, target int) {
	r.Kind = "focus"
	r.Classes = len(weights)
	total := new(big.Int)
	for _, w := range weights {
		total.Add(total, w)
	}
	mass := func(mask uint64) *big.Int {
		value := new(big.Int)
		for mask != 0 {
			value.Add(value, weights[bits.TrailingZeros64(mask)])
			mask &= mask - 1
		}
		return value
	}
	ppm := func(n *big.Int) int {
		scaled := new(big.Int).Mul(n, big.NewInt(1_000_000))
		return int(scaled.Quo(scaled, total).Int64())
	}
	for i := range r.Rank {
		b := &r.Rank[i]
		slices.Sort(b.Hypotheses)
		b.mass = mass(b.classes)
		b.SupportPPM = ppm(b.mass)
	}
	slices.SortFunc(r.Rank, func(a, b branchRank) int { return cmp.Or(b.mass.Cmp(a.mass), cmp.Compare(a.ID, b.ID)) })
	// Score additional coverage, not the sum of overlapping branch scores.
	var covered uint64
	for len(r.Active) < width && r.CoveredPPM < target {
		best := new(big.Int)
		var next int
		for i, b := range r.Rank {
			if gain := mass(b.classes &^ covered); gain.Cmp(best) > 0 {
				best = gain
				next = i
			}
		}
		covered |= r.Rank[next].classes
		r.Active = append(r.Active, r.Rank[next].ID)
		r.CoveredPPM = ppm(mass(covered))
	}
}
