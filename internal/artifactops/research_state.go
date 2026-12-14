package artifactops

import (
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// MaxResearchStateBytes is independent of the smaller decision/selector cap.
const MaxResearchStateBytes = 64 << 10

type cycleState struct {
	Schema       string           `json:"schema" strictjson:"required"`
	Turn         int              `json:"turn" strictjson:"required"`
	Goal         string           `json:"goal" strictjson:"required"`
	Source       string           `json:"sourceDigest" strictjson:"required"`
	Candidates   []cycleCandidate `json:"candidates" strictjson:"required"`
	Observations []cycleReading   `json:"observations" strictjson:"required"`
	Menu         []cycleChoice    `json:"menu" strictjson:"required"`
	History      []cycleRecord    `json:"history" strictjson:"required"`
}

type cycleCandidate struct {
	Key         string `json:"key" strictjson:"required"`
	Parent      string `json:"parent,omitempty"`
	Rule        string `json:"rule" strictjson:"required"`
	Assumptions string `json:"assumptions" strictjson:"required"`
	Scope       string `json:"scope" strictjson:"required"`
	Producer    string `json:"producer" strictjson:"required"`
	Reserve     bool   `json:"reserve" strictjson:"required"`
}

type forecastCell struct {
	Kind   string `json:"kind" strictjson:"required"`
	Value  *int   `json:"value,omitempty"`
	Reason string `json:"reason,omitempty"`
}
type predictionTable map[string]forecastCell

type cycleReading struct {
	ID          string          `json:"id" strictjson:"required"`
	Group       string          `json:"group" strictjson:"required"`
	Revision    int             `json:"revision" strictjson:"required"`
	Fact        bool            `json:"fact" strictjson:"required"`
	Value       int             `json:"value" strictjson:"required"`
	Predictions predictionTable `json:"predictions" strictjson:"required"`
}
type cycleChoice struct {
	Action      string          `json:"action" strictjson:"required"`
	Target      string          `json:"target" strictjson:"required"`
	Predictions predictionTable `json:"predictions" strictjson:"required"`
}
type cycleRecord struct {
	Decision   string `json:"decisionDigest" strictjson:"required"`
	Attempt    string `json:"attemptDigest" strictjson:"required"`
	Productive bool   `json:"productive" strictjson:"required"`
}

func cycleText(s string, limit int) bool {
	return len(s) <= limit && strings.TrimSpace(s) != "" && utf8.ValidString(s)
}
func cycleKey(s string) bool {
	id, v, ok := strings.Cut(s, "@")
	n, err := strconv.Atoi(v)
	return ok && researchID.MatchString(id) && err == nil && n > 0 && n <= 65535 && strconv.Itoa(n) == v
}

func (p predictionTable) valid(keys map[string]bool) bool {
	if len(p) != len(keys) || p == nil {
		return false
	}
	for k, c := range p {
		if !keys[k] {
			return false
		}
		switch c.Kind {
		case "value":
			if c.Value == nil || *c.Value < 0 || *c.Value > 1 || c.Reason != "" {
				return false
			}
		case "unknown", "outside":
			if c.Value != nil || !cycleText(c.Reason, 256) {
				return false
			}
		default:
			return false
		}
	}
	return true
}

type poolView struct {
	live, reserve []string
	scores        map[string]int
	blocked       map[string]bool
	known         map[string]bool
	leader        string
	evidence      string
}

func (s cycleState) view() (poolView, error) {
	v := poolView{scores: map[string]int{}, blocked: map[string]bool{}, known: map[string]bool{}}
	if s.Schema != "contractor.research.state.v1" || !cycleText(s.Goal, 1024) || !contentdigest.Valid(s.Source) || s.Turn != len(s.History) || s.Turn > 16 || len(s.Candidates) > 64 || len(s.Menu) > 64 || len(s.Observations) > 64 {
		return v, errResearch
	}
	if s.History == nil || s.Menu == nil || s.Observations == nil || s.Candidates == nil {
		return v, errResearch
	}
	keys := map[string]bool{}
	depth := map[string]int{}
	ids := map[string]bool{}
	for _, c := range s.Candidates {
		if !cycleKey(c.Key) || keys[c.Key] || !cycleText(c.Rule, 1024) || len(c.Assumptions) > 512 || !cycleText(c.Scope, 256) || !researchID.MatchString(c.Producer) {
			return v, errResearch
		}
		if c.Parent != "" {
			if !keys[c.Parent] || depth[c.Parent] >= maxTreeDepth {
				return v, errResearch
			}
			depth[c.Key] = depth[c.Parent] + 1
		}
		keys[c.Key] = true
	}
	decisions := map[string]bool{}
	for _, r := range s.History {
		if !contentdigest.Valid(r.Decision) || !contentdigest.Valid(r.Attempt) || decisions[r.Decision] {
			return v, errResearch
		}
		decisions[r.Decision] = true
		if !r.Productive {
			v.blocked[r.Attempt] = true
		}
	}
	groups := map[string]map[string]bool{}
	eliminated := map[string]bool{}
	evidence := map[string]any{}
	for _, r := range s.Observations {
		if !researchID.MatchString(r.ID) || !researchID.MatchString(r.Group) || r.Revision < 1 || r.Revision > 65535 || r.Value < 0 || r.Value > 1 || ids[r.ID] || !r.Predictions.valid(keys) {
			return v, errResearch
		}
		ids[r.ID] = true
		evidence[r.ID] = []any{r.Group, r.Revision, r.Fact, r.Value, r.Predictions.outcomes()}
		v.known[fmt.Sprintf("%s@%d", r.ID, r.Revision)] = true
		if groups[r.Group] == nil {
			groups[r.Group] = map[string]bool{}
		}
		for k, cell := range r.Predictions {
			if cell.Value == nil || *cell.Value == r.Value {
				continue
			}
			if r.Fact {
				eliminated[k] = true
			}
			if !groups[r.Group][k] {
				groups[r.Group][k] = true
				v.scores[k]++
			}
		}
	}
	v.evidence, _ = contentdigest.JSON([]any{evidence, keys})
	best, ties := len(s.Observations)+1, 0
	for _, c := range s.Candidates {
		if eliminated[c.Key] {
			continue
		}
		if c.Reserve {
			v.reserve = append(v.reserve, c.Key)
			continue
		}
		v.live = append(v.live, c.Key)
		if n := v.scores[c.Key]; n < best {
			best = n
			v.leader = c.Key
			ties = 1
		} else if n == best {
			ties++
		}
	}
	if ties != 1 {
		v.leader = ""
	}
	seen := map[string]bool{}
	for _, o := range s.Menu {
		pair := o.Action + "/" + o.Target
		if !contracts.ValidName(o.Action) || !cycleKey(o.Target) || seen[pair] || o.Predictions == nil || (len(o.Predictions) != 0 && !o.Predictions.valid(keys)) {
			return v, errResearch
		}
		seen[pair] = true
	}
	return v, nil
}

// A copy of the input, another alias or changed prices do not make a failed
// attempt informative. A changed target, prediction or reading can do so.
func (p predictionTable) outcomes() map[string]string {
	cells := map[string]string{}
	for k, cell := range p {
		cells[k] = cell.Kind
		if cell.Value != nil {
			cells[k] = strconv.Itoa(*cell.Value)
		}
	}
	return cells
}
func (s cycleState) attempt(c cycleChoice, kind, evidence string) string {
	digest, _ := contentdigest.JSON([]any{s.Source, kind, c.Target, c.Predictions.outcomes(), evidence})
	return digest
}

// Equal concrete predictions are one class. Unknown and outside-scope
// entries support neither side of the split.
func (v poolView) separates(p predictionTable) bool {
	var bits uint8
	for _, k := range v.live {
		if n := p[k].Value; n != nil {
			bits |= 1 << *n
		}
	}
	return bits == 3
}
