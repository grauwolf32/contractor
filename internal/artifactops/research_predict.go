package artifactops

import (
	"encoding/json"
	"strings"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

type vocabulary struct {
	Schema   string                     `json:"schema" strictjson:"required"`
	Goal     string                     `json:"goal" strictjson:"required"`
	Types    map[string]string          `json:"types" strictjson:"required"`
	Outcomes map[string]json.RawMessage `json:"outcomes" strictjson:"required"`
}

type questionMenu struct {
	Schema string          `json:"schema" strictjson:"required"`
	Checks []questionInput `json:"checks" strictjson:"required"`
}

type questionInput struct {
	ID       string                     `json:"id" strictjson:"required"`
	Question string                     `json:"question" strictjson:"required"`
	Group    string                     `json:"group" strictjson:"required"`
	Channel  string                     `json:"channel" strictjson:"required"`
	Outcomes []string                   `json:"outcomes" strictjson:"required"`
	Values   map[string]json.RawMessage `json:"values" strictjson:"required"`
}

type expectations struct {
	Schema     string        `json:"schema" strictjson:"required"`
	Registry   string        `json:"registryDigest" strictjson:"required"`
	Vocabulary string        `json:"vocabularyDigest" strictjson:"required"`
	Rules      []expectation `json:"rules" strictjson:"required"`
}

type expectation struct {
	Key    string        `json:"key" strictjson:"required"`
	Scope  []condition   `json:"appliesIf" strictjson:"required"`
	Cases  []outcomeCase `json:"cases" strictjson:"required"`
	Reason string        `json:"reason" strictjson:"required"`
}

type outcomeCase struct {
	When   []condition `json:"when" strictjson:"required"`
	Expect string      `json:"expect" strictjson:"required"`
}

type condition struct {
	Field string          `json:"field" strictjson:"required"`
	Op    string          `json:"op" strictjson:"required"`
	Value json.RawMessage `json:"value" strictjson:"required"`
}

func valueType(v any) string {
	switch v.(type) {
	case string:
		return "string"
	case bool:
		return "boolean"
	case int32:
		return "integer"
	}
	return ""
}

func (v vocabulary) valid(fields map[string]string) bool {
	if v.Schema != "contractor.research.vocabulary.v1" || strings.TrimSpace(v.Goal) == "" || len(v.Goal) > 1024 || len(v.Types) != len(fields) || len(v.Outcomes) < 2 || len(v.Outcomes) > 16 {
		return false
	}
	for k := range fields {
		switch v.Types[k] {
		case "string", "integer", "boolean":
		default:
			return false
		}
	}
	seen := map[any]bool{}
	for name, raw := range v.Outcomes {
		x := scalar(raw)
		if !researchID.MatchString(name) || x == nil || seen[x] {
			return false
		}
		seen[x] = true
	}
	return true
}

func (v vocabulary) conditions(cs []condition) bool {
	if len(cs) > 4 {
		return false
	}
	for _, c := range cs {
		kind := v.Types[c.Field]
		if kind == "" || valueType(scalar(c.Value)) != kind {
			return false
		}
		switch c.Op {
		case "eq", "ne":
		case "gt", "ge", "lt", "le":
			if kind != "integer" {
				return false
			}
		default:
			return false
		}
	}
	return true
}

func (r expectation) valid(v vocabulary) bool {
	if len(r.Cases) == 0 {
		return len(r.Scope) == 0 && explanation(r.Reason)
	}
	if len(r.Cases) > 4 || r.Reason != "" || !v.conditions(r.Scope) {
		return false
	}
	for _, c := range r.Cases {
		if v.Outcomes[c.Expect] == nil || !v.conditions(c.When) {
			return false
		}
	}
	return true
}

func matchesAll(cs []condition, fields map[string]any) bool {
	for _, c := range cs {
		x, y := fields[c.Field], scalar(c.Value)
		switch c.Op {
		case "eq":
			if x != y {
				return false
			}
		case "ne":
			if x == y {
				return false
			}
		default:
			if !integerMatch(x.(int32), c.Op, y.(int32)) {
				return false
			}
		}
	}
	return true
}

func (r expectation) predict(fields map[string]any, v vocabulary) prediction {
	outside, ambiguous, missing := "outside declared scope", "conflicting consequences", "no stated consequence"
	if len(r.Cases) == 0 {
		return prediction{Unknown: &r.Reason}
	}
	if !matchesAll(r.Scope, fields) {
		return prediction{Outside: &outside}
	}
	var label string
	for _, c := range r.Cases {
		if matchesAll(c.When, fields) {
			if label != "" && c.Expect != label {
				return prediction{Unknown: &ambiguous}
			}
			label = c.Expect
		}
	}
	if label == "" {
		return prediction{Unknown: &missing}
	}
	return prediction{Value: v.Outcomes[label]}
}

// PredictResearch compiles conditional consequences without access to any
// observation or ground truth. The same producer handles numeric boundaries,
// categories and booleans. Table consumers do not parse these conditions.
func PredictResearch(registry, dictionary, rules, menu []byte) ([]byte, error) {
	var s ResearchRegistry
	var v vocabulary
	var a expectations
	var m questionMenu
	if !decodeResearch(registry, &s) || !s.valid() || !decodeResearch(dictionary, &v) || !v.valid(s.Fields) ||
		!decodeResearch(rules, &a) || a.Schema != "contractor.research.expectations.v1" || a.Registry != contentdigest.Bytes(registry) || a.Vocabulary != contentdigest.Bytes(dictionary) || len(a.Rules) != len(s.Hypotheses) ||
		!decodeResearch(menu, &m) || m.Schema != "contractor.research.questions.v1" || len(m.Checks) < 1 || len(m.Checks) > MaxTreeQuestions {
		return nil, errResearch
	}
	t := researchTable{Schema: "contractor.research.table.v1", Goal: v.Goal, Registry: a.Registry, Vocabulary: a.Vocabulary, Rules: contentdigest.Bytes(rules), Menu: contentdigest.Bytes(menu)}
	for i, h := range s.Hypotheses {
		if a.Rules[i].Key != h.Key || !a.Rules[i].valid(v) {
			return nil, errResearch
		}
		t.Versions = append(t.Versions, tableVersion{h.Key, h.ID, h.Revision, h.Parent})
	}
	for _, q := range m.Checks {
		if len(q.Values) != len(v.Types) || len(q.Outcomes) < 2 || len(q.Outcomes) > len(v.Outcomes) {
			return nil, errResearch
		}
		fields := map[string]any{}
		for k, kind := range v.Types {
			x := scalar(q.Values[k])
			if valueType(x) != kind {
				return nil, errResearch
			}
			fields[k] = x
		}
		row := tableCheck{ID: q.ID, Question: q.Question, Group: q.Group, Channel: q.Channel, Predictions: map[string]prediction{}}
		for _, label := range q.Outcomes {
			row.Outcomes = append(row.Outcomes, v.Outcomes[label])
		}
		for _, r := range a.Rules {
			row.Predictions[r.Key] = r.predict(fields, v)
		}
		t.Checks = append(t.Checks, row)
	}
	if !t.valid() {
		return nil, errResearch
	}
	return researchJSON(t)
}
