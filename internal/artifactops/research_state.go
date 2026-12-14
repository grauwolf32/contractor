package artifactops

import (
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const MaxResearchStateBytes = 64 << 10

// ResearchInput checks the envelope only. Consumers validate their own schema,
// and their digests cover the original whitespace, escapes and number spelling.
func ResearchInput(raw string) ([]byte, error) {
	if len(raw) > MaxResearchStateBytes || !utf8.ValidString(raw) {
		return nil, errResearch
	}
	body := strings.TrimLeft(raw, " \t\n\r")
	if len(body) == 0 || (body[0] != '[' && body[0] != '{') {
		return nil, errResearch
	}
	data := []byte(raw)
	if !strictjson.ValidUnicodeEscapes(data) || strictjson.RejectDuplicateKeys(data) != nil {
		return nil, errResearch
	}
	return data, nil
}

type cycleState struct {
	Schema       string           `json:"schema" strictjson:"required"`
	Turn         int              `json:"turn" strictjson:"required"`
	Goal         string           `json:"goal" strictjson:"required"`
	Source       string           `json:"sourceDigest" strictjson:"required"`
	Table        json.RawMessage  `json:"table,omitempty"`
	Candidates   []cycleCandidate `json:"candidates" strictjson:"required"`
	Observations []tableAnswer    `json:"observations" strictjson:"required"`
	Menu         []cycleChoice    `json:"menu" strictjson:"required"`
	Seed         *cycleSeed       `json:"seed,omitempty"`
	Incumbent    string           `json:"incumbent,omitempty"`
	History      []cycleRecord    `json:"history" strictjson:"required"`
}
type cycleCandidate struct {
	Key          string `json:"key" strictjson:"required"`
	Rule         string `json:"rule" strictjson:"required"`
	Assumptions  string `json:"assumptions" strictjson:"required"`
	Scope        string `json:"scope" strictjson:"required"`
	Producer     string `json:"producer" strictjson:"required"`
	Local        string `json:"local,omitempty"`
	Introduced   int    `json:"introduced,omitempty"`
	Replaces     string `json:"replaces,omitempty"`
	SupersededBy string `json:"supersededBy,omitempty"`
	Reserve      bool   `json:"reserve" strictjson:"required"`
}
type predictionTable map[string]prediction
type cycleChoice struct {
	Action      string          `json:"action" strictjson:"required"`
	Target      string          `json:"target" strictjson:"required"`
	Predictions predictionTable `json:"-"`
}
type cycleRecord struct {
	Decision   string      `json:"decisionDigest" strictjson:"required"`
	Attempt    string      `json:"attemptDigest" strictjson:"required"`
	Trace      *cycleTrace `json:"trace,omitempty"`
	Productive bool        `json:"productive" strictjson:"required"`
}

func cycleText(s string, limit int) bool {
	return len(s) <= limit && strings.TrimSpace(s) != "" && utf8.ValidString(s)
}
func cycleKey(s string) bool {
	id, v, ok := strings.Cut(s, "@")
	n, err := strconv.ParseUint(v, 10, 64)
	return ok && researchID.MatchString(id) && err == nil && n > 0 && n <= contracts.MaxExactInteger && strconv.FormatUint(n, 10) == v
}

type poolView struct {
	live, reserve    []string
	blocked, known   map[string]bool
	leader, evidence string
	rows             map[string]predictionTable
}

// The state producer supplies one frozen table. Verification actions refer
// to rows, never to a second editable copy of their forecasts or scores.
func (s cycleState) view() (poolView, error) {
	v := poolView{blocked: map[string]bool{}, known: map[string]bool{}, rows: map[string]predictionTable{}}
	if s.Schema != "contractor.research.state.v1" || !cycleText(s.Goal, 1024) || !contentdigest.Valid(s.Source) || s.Turn != len(s.History) || s.Turn > 16 || len(s.Candidates) > MaxRegistryVersions || len(s.Menu) > 64 || len(s.Observations) > MaxTreeQuestions || s.History == nil || s.Menu == nil || s.Observations == nil || s.Candidates == nil {
		return v, errResearch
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
	seen := map[string]bool{}
	for _, o := range s.Menu {
		pair := o.Action + "/" + o.Target
		if !contracts.ValidName(o.Action) || !cycleKey(o.Target) || seen[pair] {
			return v, errResearch
		}
		seen[pair] = true
	}
	if len(s.Candidates) == 0 {
		if s.Table != nil || len(s.Observations) != 0 || s.Incumbent != "" {
			return v, errResearch
		}
		return v, nil
	}
	var table researchTable
	if !decodeResearch(s.Table, &table) || !table.valid() || len(table.Versions) != len(s.Candidates) || s.Goal != table.Goal {
		return v, errResearch
	}
	names := map[string]string{}
	reserve := map[string]bool{}
	scopes := map[string]string{}
	retired := map[string]bool{}
	entries := map[string]cycleCandidate{}
	for i, version := range table.Versions {
		key := fmt.Sprintf("%s@%d", version.Key, version.Revision)
		c := s.Candidates[i]
		if c.Key != key || !cycleText(c.Rule, 1024) || len(c.Assumptions) > 512 || !cycleText(c.Scope, 256) || !researchID.MatchString(c.Producer) {
			return v, errResearch
		}
		if c.Introduced < 0 || c.Introduced > s.Turn {
			return v, errResearch
		}
		if c.Replaces != "" {
			old, ok := entries[c.Replaces]
			if !ok || old.Introduced >= c.Introduced || old.Scope != c.Scope {
				return v, errResearch
			}
		}
		entries[key] = c
		scopes[version.Key] = c.Scope
		retired[key] = c.SupersededBy != ""
		names[version.Key] = key
		reserve[key] = c.Reserve
	}
	for _, c := range s.Candidates {
		if c.SupersededBy != "" && entries[c.SupersededBy].Replaces != c.Key {
			return v, errResearch
		}
	}
	var raw [][]byte
	for _, answer := range s.Observations {
		b, err := json.Marshal(answer)
		if err != nil {
			return v, errResearch
		}
		raw = append(raw, b)
	}
	// Only normalized observations from the visible state enter this projection.
	// Retained Project material is resolved separately by research-compare.
	pin := contentdigest.Bytes(s.Table)
	answers, ok := table.bindAnswers(pin, raw, nil)
	if !ok {
		return v, errResearch
	}
	classes := table.project(pin, answers, scopes)
	used := map[string]any{}
	for _, q := range table.Checks {
		target := q.ID + "@1"
		cells := predictionTable{}
		for short, p := range q.Predictions {
			cells[names[short]] = p
		}
		v.rows[target] = cells
		if y, seen := answers[q.ID]; seen {
			v.known[target] = true
			used[q.ID] = []any{q.Channel, q.Group, y, cells.outcomes()}
		}
	}
	v.evidence, _ = contentdigest.JSON([]any{names, used})
	// Keep one vote per class. A representative identifies the leader's
	// prediction without converting a class tie into an exact-rule verdict.
	var best *behaviorClass
	for i := range classes.Classes {
		class := &classes.Classes[i]
		var active string
		for _, short := range class.Members {
			key := names[short]
			if retired[key] {
				continue
			}
			if reserve[key] {
				v.reserve = append(v.reserve, key)
				continue
			}
			v.live = append(v.live, key)
			if active == "" {
				active = key
			}
		}
		if active == "" {
			continue
		}
		if best == nil {
			best = class
			v.leader = active
		} else if compareClasses(*best, *class) == 0 {
			v.leader = ""
		}
	}
	// An open hypothesis can still be refined or restored. It cannot
	// contribute a concrete vote or split a pair.
	for _, k := range classes.Open {
		if retired[names[k]] {
			continue
		}
		if reserve[names[k]] {
			v.reserve = append(v.reserve, names[k])
		} else {
			v.live = append(v.live, names[k])
		}
	}
	if s.Incumbent != "" {
		if !slices.Contains(v.live, s.Incumbent) {
			return v, errResearch
		}
		v.leader = s.Incumbent
	}
	return v, nil
}

// Canonicalize typed values; wording and producer ordering are immaterial.
func (p predictionTable) outcomes() map[string]any {
	cells := map[string]any{}
	for k, cell := range p {
		if cell.Value != nil {
			cells[k] = scalar(cell.Value)
		} else {
			cells[k] = []bool{cell.Outside != nil}
		}
	}
	return cells
}
func (s cycleState) attempt(c cycleChoice, kind, evidence string) string {
	digest, _ := contentdigest.JSON([]any{s.Source, kind, c.Target, c.Predictions.outcomes(), evidence})
	return digest
}

func (v poolView) separates(p predictionTable) bool {
	var first any
	for _, k := range v.live {
		if x := scalar(p[k].Value); x != nil {
			if first != nil && x != first {
				return true
			}
			first = x
		}
	}
	return false
}
