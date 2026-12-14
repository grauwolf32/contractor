package artifactops

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// MaxRegistryVersions bounds one complete interpreter session.
const MaxRegistryVersions = 16

// RegistryVersion preserves the server-assigned identity behind a short label.
// Parent is resolved against the same immutable revision set before publication.
type RegistryVersion struct {
	Key       string            `json:"key" strictjson:"required"`
	ID        string            `json:"id" strictjson:"required"`
	Revision  uint64            `json:"revision" strictjson:"required"`
	Parent    *string           `json:"parent,omitempty"`
	Statement string            `json:"statement" strictjson:"required"`
	Scope     map[string]string `json:"scope" strictjson:"required"`
}

// ResearchRegistry is the only input the interpreter needs. There are no
// measured outcomes, test cases, storage handles or model-provided IDs.
type ResearchRegistry struct {
	Schema        string            `json:"schema" strictjson:"required"`
	AuditID       string            `json:"auditId" strictjson:"required"`
	AuditRevision uint64            `json:"auditRevision" strictjson:"required"`
	Fields        map[string]string `json:"fields" strictjson:"required"`
	Hypotheses    []RegistryVersion `json:"hypotheses" strictjson:"required"`
}

func (s ResearchRegistry) valid() bool {
	if s.Schema != "contractor.research.registry.v1" || !contracts.ValidResourceID(s.AuditID) || s.AuditRevision == 0 || s.AuditRevision > contracts.MaxExactInteger ||
		len(s.Fields) < 1 || len(s.Fields) > 8 || len(s.Hypotheses) < 1 || len(s.Hypotheses) > MaxRegistryVersions {
		return false
	}
	for k, description := range s.Fields {
		if !researchID.MatchString(k) || strings.TrimSpace(description) == "" || len(description) > 256 {
			return false
		}
	}
	ids := map[string]bool{}
	var tree researchTree
	for i, h := range s.Hypotheses {
		if h.Key != fmt.Sprintf("H%d", i+1) || !contracts.ValidResourceID(h.ID) || ids[h.ID] || h.Revision == 0 || h.Revision > contracts.MaxExactInteger || strings.TrimSpace(h.Statement) == "" || h.Scope == nil {
			return false
		}
		ids[h.ID] = true
		tree.Nodes = append(tree.Nodes, treeNode{h.Key, h.Parent})
	}
	_, ok := tree.branches()
	return ok
}

// Encode validates the complete graph, including unused parents.
func (s ResearchRegistry) Encode() ([]byte, error) {
	if !s.valid() {
		return nil, errResearch
	}
	return researchJSON(s)
}

func researchJSON(v any) ([]byte, error) {
	raw, err := json.Marshal(v)
	if err != nil || len(raw) > MaxResearchBytes {
		return nil, errResearch
	}
	return raw, nil
}

type ruleTerm struct {
	Field string `json:"field" strictjson:"required"`
	Op    string `json:"op" strictjson:"required"`
	Value int32  `json:"value" strictjson:"required"`
}
type interpretation struct {
	Key    string     `json:"key" strictjson:"required"`
	Mode   string     `json:"mode" strictjson:"required"`
	Terms  []ruleTerm `json:"terms" strictjson:"required"`
	Reason string     `json:"reason" strictjson:"required"`
}
type interpretations struct {
	Schema         string           `json:"schema" strictjson:"required"`
	RegistryDigest string           `json:"registryDigest" strictjson:"required"`
	Rules          []interpretation `json:"rules" strictjson:"required"`
}
type experimentInput struct {
	ID     string           `json:"id" strictjson:"required"`
	Values map[string]int32 `json:"values" strictjson:"required"`
}
type experimentMenu struct {
	Schema      string            `json:"schema" strictjson:"required"`
	Level       int               `json:"level" strictjson:"required"`
	Width       int               `json:"width" strictjson:"required"`
	TargetPPM   int               `json:"targetPpm" strictjson:"required"`
	Constraints []experimentInput `json:"constraints" strictjson:"required"`
	Sources     []inputGroup      `json:"sources" strictjson:"required"`
}

type inputGroup struct {
	ID     string            `json:"id" strictjson:"required"`
	Noise  int               `json:"noisePermille" strictjson:"required"`
	Flip   int               `json:"sharedFlipPermille" strictjson:"required"`
	Checks []experimentInput `json:"checks" strictjson:"required"`
}

func (r interpretation) valid(fields map[string]string) bool {
	if r.Mode == "unknown" {
		return len(r.Terms) == 0 && strings.TrimSpace(r.Reason) != "" && utf8.RuneCountInString(r.Reason) <= 160
	}
	if (r.Mode != "all" && r.Mode != "any") || len(r.Terms) < 1 || len(r.Terms) > 4 || r.Reason != "" {
		return false
	}
	for _, t := range r.Terms {
		if _, ok := fields[t.Field]; !ok {
			return false
		}
		switch t.Op {
		case "eq", "ge", "gt", "le", "lt":
		default:
			return false
		}
	}
	return true
}

func integerMatch(x int32, op string, y int32) bool {
	switch op {
	case "eq":
		return x == y
	case "ge":
		return x >= y
	case "gt":
		return x > y
	case "le":
		return x <= y
	case "lt":
		return x < y
	}
	return false
}

func (r interpretation) predict(values map[string]int32) int {
	for _, t := range r.Terms {
		hit := integerMatch(values[t.Field], t.Op, t.Value)
		if r.Mode == "any" && hit {
			return 1
		}
		if r.Mode == "all" && !hit {
			return 0
		}
	}
	if r.Mode == "all" {
		return 1
	}
	return 0
}

// ForecastResearch evaluates a closed comparison language. The Worker never
// supplies order, relationships, test values, predicted cells or answers.
func ForecastResearch(snapshot, rules, menu []byte) ([]byte, error) {
	var s ResearchRegistry
	var a interpretations
	var m experimentMenu
	if !decodeResearch(snapshot, &s) || !s.valid() || !decodeResearch(rules, &a) || a.Schema != "contractor.research.rules.v1" ||
		a.RegistryDigest != contentdigest.Bytes(snapshot) || len(a.Rules) != len(s.Hypotheses) ||
		!decodeResearch(menu, &m) || m.Schema != "contractor.research.menu.v1" {
		return nil, errResearch
	}
	tree := researchTree{Schema: "contractor.research.tree.v1", Level: m.Level, Width: m.Width, TargetPPM: m.TargetPPM, Constraints: []forecast{}, Sources: []forecastSource{}}
	// Bind even coincidentally identical forecast vectors to their original
	// versions and question meanings. Local node names remain readable.
	pin := contentdigest.Bytes([]byte(a.RegistryDigest + contentdigest.Bytes(rules) + contentdigest.Bytes(menu)))[7:39]
	name := func(k string) string { return k + "_" + pin }
	var active []interpretation
	for i, h := range s.Hypotheses {
		r := a.Rules[i]
		if r.Key != h.Key || !r.valid(s.Fields) {
			return nil, errResearch
		}
		node := treeNode{ID: name(h.Key)}
		if h.Parent != nil {
			parent := name(*h.Parent)
			node.Parent = &parent
		}
		tree.Nodes = append(tree.Nodes, node)
		if r.Mode != "unknown" {
			tree.Hypotheses = append(tree.Hypotheses, node.ID)
			active = append(active, r)
		}
	}
	count := 0
	evaluate := func(inputs []experimentInput) ([]forecast, bool) {
		count += len(inputs)
		if count > MaxTreeQuestions {
			return nil, false
		}
		rows := make([]forecast, 0, len(inputs))
		for _, input := range inputs {
			if len(input.Values) != len(s.Fields) {
				return nil, false
			}
			for k := range s.Fields {
				if _, ok := input.Values[k]; !ok {
					return nil, false
				}
			}
			row := forecast{ID: input.ID, Predictions: []int{}}
			for _, r := range active {
				row.Predictions = append(row.Predictions, r.predict(input.Values))
			}
			rows = append(rows, row)
		}
		return rows, true
	}
	var ok bool
	if tree.Constraints, ok = evaluate(m.Constraints); !ok {
		return nil, errResearch
	}
	for _, source := range m.Sources {
		rows, ok := evaluate(source.Checks)
		if !ok {
			return nil, errResearch
		}
		tree.Sources = append(tree.Sources, forecastSource{source.ID, source.Noise, source.Flip, rows})
	}
	if _, ok := tree.bind(treeReadings{}, treeReadings{}); !ok || !tree.validSettings() {
		return nil, errResearch
	}
	if len(active) == 0 {
		// A successful explicit request for clarification cannot be ranked as
		// an ordinary tree. Keep the exact reasons in the rules artifact.
		return researchJSON(map[string]string{"schema": "contractor.research.open.v1", "registryDigest": a.RegistryDigest, "rulesDigest": contentdigest.Bytes(rules), "menuDigest": contentdigest.Bytes(menu)})
	}
	return researchJSON(tree)
}
