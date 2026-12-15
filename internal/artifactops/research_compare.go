package artifactops

import (
	"cmp"
	"slices"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

type comparison struct {
	Schema       string          `json:"schema"`
	TreeDigest   string          `json:"treeDigest"`
	Kind         string          `json:"kind"`
	Reason       string          `json:"reason"`
	Choice       string          `json:"choice,omitempty"`
	Pairs        int             `json:"pairs"`
	Observations int             `json:"observations"`
	Classes      []behaviorClass `json:"classes"`
	Open         []string        `json:"open"`
	Excluded     []string        `json:"excluded"`
}

type behaviorClass struct {
	Members   []string `json:"members"`
	Support   int      `json:"supportGroups"`
	Conflict  int      `json:"conflictGroups"`
	Mixed     int      `json:"mixedGroups"`
	forecasts [MaxTreeQuestions]any
}

// CompareResearch is a pure projection over the entire frozen table and
// current selection. Replacing a selection never adds a second old vote.
func CompareResearch(raw []byte, facts, evidence [][]byte) ([]byte, error) {
	var t researchTable
	if !decodeResearch(raw, &t) || !t.valid() {
		return nil, errResearch
	}
	pin := contentdigest.Bytes(raw)
	answers, ok := t.bindAnswers(pin, facts, evidence)
	if !ok {
		return nil, errResearch
	}
	return researchJSON(t.compare(pin, answers))
}

func compareClasses(a, b behaviorClass) int {
	return cmp.Or(cmp.Compare(a.Conflict, b.Conflict), cmp.Compare(b.Support, a.Support), cmp.Compare(a.Mixed, b.Mixed))
}

func (t researchTable) compare(pin string, answers map[string]any) comparison {
	c := t.project(pin, answers, nil)
	// An open family organizes its refinements. A structural root alone
	// must not force another round after the leaves have exhausted the menu.
	parents := map[string]bool{}
	for _, v := range t.Versions {
		if v.Parent != nil {
			parents[*v.Parent] = true
		}
	}
	unresolved := slices.ContainsFunc(c.Open, func(key string) bool { return !parents[key] })
	c.choose(t.Checks, answers, unresolved)
	return c
}

// Group and score the frozen cells independently of any action policy.
// Cycles keep their own choice and stopping rules. Only the standalone
// comparison computes the recommendation for its report.
func (t researchTable) project(pin string, answers map[string]any, scopes map[string]string) comparison {
	c := comparison{Schema: "contractor.research.comparison.v1", TreeDigest: pin, Observations: len(answers), Classes: []behaviorClass{}, Open: []string{}, Excluded: []string{}}
	type signature struct {
		vector            [MaxTreeQuestions]any
		scope, incomplete string
	}
	bySignature := map[signature]int{}
	for _, v := range t.Versions {
		b := behaviorClass{Members: []string{v.Key}}
		groups := map[string]uint8{}
		excluded, applicable, complete := false, false, true
		for i, q := range t.Checks {
			x := scalar(q.Predictions[v.Key].Value)
			if x == nil {
				complete = false
				continue
			}
			applicable = true
			b.forecasts[i] = x
			if y, seen := answers[q.ID]; seen {
				if y == x {
					groups[q.Group] |= 1
				} else if q.Channel == "fact" {
					excluded = true
					break
				} else {
					groups[q.Group] |= 2
				}
			}
		}
		switch {
		case excluded:
			c.Excluded = append(c.Excluded, v.Key)
		case !applicable:
			c.Open = append(c.Open, v.Key)
		default:
			key := signature{vector: b.forecasts, scope: scopes[v.Key]}
			if scopes != nil && !complete {
				key.incomplete = v.Key
			}
			if j, seen := bySignature[key]; seen {
				c.Classes[j].Members = append(c.Classes[j].Members, v.Key)
				continue
			}
			for _, mask := range groups {
				switch mask {
				case 1:
					b.Support++
				case 2:
					b.Conflict++
				case 3:
					b.Mixed++
				}
			}
			bySignature[key] = len(c.Classes)
			c.Classes = append(c.Classes, b)
		}
	}
	// The ordering is for inspection and targeted verification only. No
	// confidence estimates or independence claims follow from these counts.
	slices.SortStableFunc(c.Classes, compareClasses)
	return c
}

func (c *comparison) choose(checks []tableCheck, answers map[string]any, unresolved bool) {
	if len(c.Classes) == 0 {
		c.Kind, c.Reason = "expand", "contradicted"
		if unresolved {
			c.Kind, c.Reason = "clarify", "no_testable_version"
		}
		return
	}
	used := map[string]bool{}
	for _, q := range checks {
		if answers[q.ID] != nil {
			used[q.Group] = true
		}
	}
	bestFresh := false
	bestRank := len(c.Classes)
	for i, q := range checks {
		if answers[q.ID] != nil {
			continue
		}
		pairs, first := 0, len(c.Classes)
		for j := range c.Classes {
			x := c.Classes[j].forecasts[i]
			if x == nil {
				continue
			}
			first = min(first, j)
			for k := j + 1; k < len(c.Classes); k++ {
				if y := c.Classes[k].forecasts[i]; y != nil && y != x {
					pairs++
				}
			}
		}
		if first == len(c.Classes) {
			continue
		}
		fresh := !used[q.Group]
		if c.Choice == "" || pairs > c.Pairs || (pairs == c.Pairs && (fresh && !bestFresh || fresh == bestFresh && first < bestRank)) {
			c.Choice, c.Pairs, bestFresh, bestRank = q.ID, pairs, fresh, first
		}
	}
	switch {
	case c.Pairs > 0:
		c.Kind, c.Reason = "discriminate", "distinct_predictions"
	case c.Choice != "":
		c.Kind, c.Reason = "verify", "testable_prediction"
	case unresolved:
		c.Kind, c.Reason = "clarify", "unresolved_versions"
	default:
		c.Kind, c.Reason = "stop", "no_further_check"
	}
}
