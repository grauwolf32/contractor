package artifactops

import (
	"encoding/json"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// A frozen comparison is independent of the language that produced it.
// Each row has its own outcome space. A question may have no useful split.
type researchTable struct {
	Schema     string         `json:"schema" strictjson:"required"`
	Goal       string         `json:"goal" strictjson:"required"`
	Registry   string         `json:"registryDigest" strictjson:"required"`
	Rules      string         `json:"rulesDigest" strictjson:"required"`
	Vocabulary string         `json:"vocabularyDigest" strictjson:"required"`
	Menu       string         `json:"menuDigest" strictjson:"required"`
	Versions   []tableVersion `json:"versions" strictjson:"required"`
	Checks     []tableCheck   `json:"checks" strictjson:"required"`
}

type tableVersion struct {
	Key      string  `json:"key" strictjson:"required"`
	ID       string  `json:"id" strictjson:"required"`
	Revision uint64  `json:"revision" strictjson:"required"`
	Parent   *string `json:"parent,omitempty"`
}

type tableCheck struct {
	ID          string                `json:"id" strictjson:"required"`
	Question    string                `json:"question" strictjson:"required"`
	Group       string                `json:"group" strictjson:"required"`
	Channel     string                `json:"channel" strictjson:"required"`
	Outcomes    []json.RawMessage     `json:"outcomes" strictjson:"required"`
	Predictions map[string]prediction `json:"predictions" strictjson:"required"`
}

type prediction struct {
	Value   json.RawMessage `json:"value,omitempty"`
	Unknown *string         `json:"unknown,omitempty"`
	Outside *string         `json:"outside,omitempty"`
}

func explanation(s string) bool {
	return strings.TrimSpace(s) != "" && utf8.RuneCountInString(s) <= 160
}

// Parse integers directly. In particular false, 0 and "0" are distinct keys.
// Interface values returned here are comparable and safe as map keys.
func scalar(raw json.RawMessage) any {
	if len(raw) == 0 {
		return nil
	}
	switch raw[0] {
	case '"':
		var s string
		if json.Unmarshal(raw, &s) == nil && explanation(s) {
			return s
		}
	case 't', 'f':
		var b bool
		if json.Unmarshal(raw, &b) == nil {
			return b
		}
	case 'n':
	default:
		var n int32
		if json.Unmarshal(raw, &n) == nil {
			return n
		}
	}
	return nil
}

func (p prediction) valid(domain map[any]bool) bool {
	if p.Unknown != nil {
		return p.Outside == nil && p.Value == nil && explanation(*p.Unknown)
	}
	if p.Outside != nil {
		return p.Value == nil && explanation(*p.Outside)
	}
	return domain[scalar(p.Value)]
}

func (t researchTable) valid() bool {
	if t.Schema != "contractor.research.table.v1" || strings.TrimSpace(t.Goal) == "" || len(t.Goal) > 1024 ||
		!contentdigest.Valid(t.Registry) || !contentdigest.Valid(t.Rules) || !contentdigest.Valid(t.Vocabulary) || !contentdigest.Valid(t.Menu) ||
		len(t.Versions) < 1 || len(t.Versions) > MaxRegistryVersions || len(t.Checks) < 1 || len(t.Checks) > MaxTreeQuestions {
		return false
	}
	ids := map[string]bool{}
	var graph researchTree
	for _, v := range t.Versions {
		if !contracts.ValidResourceID(v.ID) || ids[v.ID] || v.Revision == 0 || v.Revision > contracts.MaxExactInteger {
			return false
		}
		ids[v.ID] = true
		graph.Nodes = append(graph.Nodes, treeNode{v.Key, v.Parent})
	}
	// A flat pool or several independent roots are also legitimate.
	if _, ok := graph.branchMap(false); !ok {
		return false
	}
	seen := map[string]bool{}
	for _, q := range t.Checks {
		if seen[q.ID] || !researchID.MatchString(q.ID) || !researchID.MatchString(q.Group) || strings.TrimSpace(q.Question) == "" || len(q.Question) > 512 ||
			(q.Channel != "fact" && q.Channel != "evidence") || len(q.Outcomes) < 2 || len(q.Outcomes) > 16 || len(q.Predictions) != len(t.Versions) {
			return false
		}
		seen[q.ID] = true
		domain := map[any]bool{}
		for _, o := range q.Outcomes {
			value := scalar(o)
			if value == nil || domain[value] {
				return false
			}
			domain[value] = true
		}
		for _, v := range t.Versions {
			if !q.Predictions[v.Key].valid(domain) {
				return false
			}
		}
	}
	return true
}

type tableAnswer struct {
	Schema     string          `json:"schema" strictjson:"required"`
	TreeDigest string          `json:"treeDigest" strictjson:"required"`
	ID         string          `json:"id" strictjson:"required"`
	Observed   json.RawMessage `json:"observed" strictjson:"required"`
}

// Bind only retained materials supplied by the existing selection owner.
func (t researchTable) bindAnswers(pin string, facts, evidence [][]byte) (map[string]any, bool) {
	if len(facts)+len(evidence) > MaxTreeQuestions {
		return nil, false
	}
	rows := map[string]tableCheck{}
	for _, q := range t.Checks {
		rows[q.ID] = q
	}
	seen := map[string]any{}
	for channel, batch := range [][][]byte{facts, evidence} {
		for _, raw := range batch {
			var a tableAnswer
			if !decodeResearch(raw, &a) || a.Schema != "contractor.research.answer.v1" || a.TreeDigest != pin {
				return nil, false
			}
			q, ok := rows[a.ID]
			y := scalar(a.Observed)
			if !ok || y == nil || (channel == 1 && q.Channel == "fact") || (seen[a.ID] != nil && seen[a.ID] != y) {
				return nil, false
			}
			allowed := false
			for _, o := range q.Outcomes {
				if scalar(o) == y {
					allowed = true
					break
				}
			}
			if !allowed {
				return nil, false
			}
			seen[a.ID] = y
		}
	}
	return seen, true
}
