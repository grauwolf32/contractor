package contracts

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

const ResearchIDPattern = "^[A-Za-z_][A-Za-z0-9_]{0,47}$"
const coverageCalibration = "sha256:1618ed54f1a170bee19c5f0224b7ed36f3abd3a6fee9ebff502592d87c34d730"

var researchID = regexp.MustCompile(ResearchIDPattern)

// ResearchPolicy contains only catalog literals. Parameters use decimal
// strings to preserve the same representation through YAML and JSON.
type ResearchPolicy struct {
	Strategy    string `json:"strategy"`
	Evidence    string `json:"evidence,omitempty"`
	Calibration string `json:"calibration,omitempty"`
	Origins     string `json:"origins,omitempty"`
	Mode        string `json:"mode"`
	Cutoff      int    `json:"cutoff"`
	Epsilon     int    `json:"epsilonPpm"`
	Seed        int    `json:"seed"`
}

func ParseResearchPolicy(args map[string]ToolArgumentBinding) (ResearchPolicy, error) {
	p := ResearchPolicy{Mode: "choose", Cutoff: 2}
	invalid := fmt.Errorf("select-action requires a pinned strategy and compatible literal parameters")
	for name, b := range args {
		s, ok := b.Value.(string)
		if !ok || b.Source != "literal" || b.Parse != "" || b.Name != "" || b.Optional || b.Default != nil {
			return p, invalid
		}
		switch name {
		case "strategy":
			p.Strategy = s
		case "evidence":
			if s != "coverage@1" {
				return p, invalid
			}
			p.Evidence = s
		case "calibration":
			if s != coverageCalibration {
				return p, invalid
			}
			p.Calibration = s
		case "origins":
			if s == "" {
				return p, invalid
			}
			p.Origins = s
		case "mode":
			p.Mode = s
		default:
			n, err := strconv.Atoi(s)
			if err != nil || n < 0 || strconv.Itoa(n) != s {
				return p, invalid
			}
			switch name {
			case "cutoff":
				if n > 16 {
					return p, invalid
				}
				p.Cutoff = n
			case "epsilonPpm":
				if n > 1000000 {
					return p, invalid
				}
				p.Epsilon = n
			case "seed":
				if n > 2147483647 {
					return p, invalid
				}
				p.Seed = n
			default:
				return p, invalid
			}
		}
	}
	if p.Mode != "choose" && p.Mode != "finish" {
		return p, invalid
	}
	if _, ok := p.Coverage(); !ok {
		return p, invalid
	}
	_, seed := args["seed"]
	_, eps := args["epsilonPpm"]
	_, cutoff := args["cutoff"]
	if (p.Strategy == "epsilon-greedy@1") != seed || seed != eps || cutoff && p.Strategy != "explore-verify@1" {
		return p, invalid
	}
	switch p.Strategy {
	case "round-robin@1", "adaptive@1", "explore-verify@1", "greedy@1", "epsilon-greedy@1":
		return p, nil
	}
	return p, invalid
}

// Coverage binds every admissible check to its authorized origin. Group
// names in an untrusted table alone never confer reliability or independence.
func (p ResearchPolicy) Coverage() (map[string]string, bool) {
	if p.Evidence == "" && p.Calibration == "" && p.Origins == "" {
		return nil, true
	}
	if p.Evidence != "coverage@1" || p.Calibration != coverageCalibration || len(p.Origins) > 783 {
		return nil, false
	}
	pins := map[string]string{}
	groups := map[string]int{}
	for pair := range strings.SplitSeq(p.Origins, ",") {
		id, g, ok := strings.Cut(pair, "=")
		if !ok || !researchID.MatchString(id) || !researchID.MatchString(g) || pins[id] != "" {
			return nil, false
		}
		pins[id] = g
		groups[g]++
	}
	if len(pins) != 8 || len(groups) != 4 && len(groups) != 8 {
		return nil, false
	}
	for _, n := range groups {
		if n != 8/len(groups) {
			return nil, false
		}
	}
	return pins, true
}

// ResearchAction pins a class of work and the sum of its participant grants.
type ResearchAction struct {
	Workflow string `json:"workflow"`
	Digest   string `json:"digest"`
	Kind     string `json:"kind"`
	Tokens   int64  `json:"tokens"`
}

func (a ResearchAction) Verification() bool {
	switch a.Kind {
	case "observe", "discriminate", "falsify", "reread":
		return true
	}
	return false
}
func (a ResearchAction) Valid() bool {
	return (a.Kind == "explore" || a.Kind == "expand" || a.Kind == "refine" || a.Verification()) && a.Tokens >= 0 && a.Tokens <= MaxExactInteger
}
