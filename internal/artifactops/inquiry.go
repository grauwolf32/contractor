package artifactops

import (
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type inquiryMenu struct {
	Kind       string                `json:"kind" strictjson:"required"`
	State      contracts.ArtifactRef `json:"state" strictjson:"required"`
	Hypotheses []string              `json:"hypotheses" strictjson:"required"`
	Questions  []menuQuestion        `json:"questions" strictjson:"required"`
}
type menuQuestion struct {
	Question string        `json:"question" strictjson:"required"`
	Groups   []answerGroup `json:"groups" strictjson:"required"`
}
type answerGroup struct {
	Members  []int  `json:"members" strictjson:"required"`
	Expected string `json:"expected" strictjson:"required"`
}
type inquiryPrediction struct {
	Hypothesis string `json:"hypothesis"`
	Expected   string `json:"expected"`
}
type inquiryDecision struct {
	Kind        string                `json:"kind"`
	State       contracts.ArtifactRef `json:"state"`
	Question    string                `json:"question"`
	Predictions []inquiryPrediction   `json:"predictions"`
}

func uniqueInquiryText(seen map[string]bool, text string) bool {
	key := strings.TrimSpace(text)
	if key == "" || utf8.RuneCountInString(text) > 1024 || seen[key] {
		return false
	}
	seen[key] = true
	return true
}

// score counts cross-group pairs once. An omitted index is unknown, never
// an outcome group. Emit predictions in pool order to keep history IDs stable.
func (q menuQuestion) score(pool []string) ([]inquiryPrediction, int, error) {
	if q.Groups == nil || len(q.Groups) > len(pool) {
		return nil, 0, errResearch
	}
	answers := make([]string, len(pool))
	seen := map[string]bool{}
	pairs, known := 0, 0
	for _, g := range q.Groups {
		if len(g.Members) < 1 || len(g.Members) > len(pool) || !uniqueInquiryText(seen, g.Expected) {
			return nil, 0, errResearch
		}
		for _, n := range g.Members {
			if n < 1 || n > len(pool) || answers[n-1] != "" {
				return nil, 0, errResearch
			}
			answers[n-1] = g.Expected
		}
		pairs += known * len(g.Members)
		known += len(g.Members)
	}
	preds := make([]inquiryPrediction, 0, known)
	for i, a := range answers {
		if a != "" {
			preds = append(preds, inquiryPrediction{pool[i], a})
		}
	}
	return preds, pairs, nil
}

// SelectQuestion ranks only the author's pinned forecasts, without inspecting
// the source. Lexical order makes ties independent of menu position.
func SelectQuestion(raw []byte) ([]byte, error) {
	m, err := validatedMenu(raw)
	if err != nil {
		return nil, err
	}
	best := inquiryDecision{Kind: "ask", State: m.State}
	maxPairs := -1
	for i, q := range m.Questions {
		preds, pairs := m.predictions[i], m.pairs[i]
		if pairs > maxPairs || (pairs == maxPairs && (len(preds) > len(best.Predictions) || (len(preds) == len(best.Predictions) && q.Question < best.Question))) {
			maxPairs = pairs
			best.Question = q.Question
			best.Predictions = preds
		}
	}
	return researchJSON(best)
}

// QuestionProposal validates the complete union at the Worker boundary.
// The operation still validates its own bytes, including direct file inputs.
func QuestionProposal(raw []byte, state contracts.ArtifactRef) (stop bool, err error) {
	if state.ValidateExact() != nil {
		return false, errResearch
	}
	var end struct {
		Kind   string                `json:"kind"`
		State  contracts.ArtifactRef `json:"state"`
		Reason string                `json:"reason"`
	}
	if decodeResearch(raw, &end) && end.Kind == "stop" && strictjson.ValidUnicodeEscapes(raw) && end.State.SameExact(state) && uniqueInquiryText(map[string]bool{}, end.Reason) {
		return true, nil
	}
	m, err := validatedMenu(raw)
	if err != nil || !m.State.SameExact(state) {
		return false, errResearch
	}
	return false, nil
}

type checkedMenu struct {
	inquiryMenu
	predictions [3][]inquiryPrediction
	pairs       [3]int
}

func validatedMenu(raw []byte) (*checkedMenu, error) {
	m := &checkedMenu{}
	if !decodeResearch(raw, &m.inquiryMenu) || !strictjson.ValidUnicodeEscapes(raw) || m.Kind != "menu" || m.State.ValidateExact() != nil || m.Hypotheses == nil || len(m.Hypotheses) > 3 || len(m.Questions) < 2 || len(m.Questions) > 3 {
		return nil, errResearch
	}
	seen := map[string]bool{}
	for _, h := range m.Hypotheses {
		if !uniqueInquiryText(seen, h) {
			return nil, errResearch
		}
	}
	clear(seen)
	for i, q := range m.Questions {
		if !uniqueInquiryText(seen, q.Question) {
			return nil, errResearch
		}
		preds, pairs, err := q.score(m.Hypotheses)
		if err != nil {
			return nil, err
		}
		m.predictions[i], m.pairs[i] = preds, pairs
	}
	return m, nil
}
