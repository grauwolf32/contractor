package contracts

import (
	"fmt"
	"strconv"
)

// ResearchPolicy contains only catalog literals. Parameters use decimal
// strings to preserve the same representation through YAML and JSON.
type ResearchPolicy struct {
	Strategy string `json:"strategy"`
	Mode     string `json:"mode"`
	Cutoff   int    `json:"cutoff"`
	Epsilon  int    `json:"epsilonPpm"`
	Seed     int    `json:"seed"`
}

func ParseResearchPolicy(args map[string]ToolArgumentBinding) (ResearchPolicy, error) {
	p := ResearchPolicy{Mode: "choose", Cutoff: 2}
	invalid := fmt.Errorf("research-next requires a pinned strategy and compatible literal parameters")
	for name, b := range args {
		s, ok := b.Value.(string)
		if !ok || b.Source != "literal" || b.Parse != "" || b.Name != "" || b.Optional || b.Default != nil {
			return p, invalid
		}
		switch name {
		case "strategy":
			p.Strategy = s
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
