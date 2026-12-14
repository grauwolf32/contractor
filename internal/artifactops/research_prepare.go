package artifactops

import (
	"encoding/json"
	"slices"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// PrepareResearch projects exact, already authorized source artifacts. Only
// a Project fact selected for a predeclared constraint can exclude a column.
// Finding prose, tool acknowledgements and Audit interpretations are never votes.
func PrepareResearch(tree []byte, facts, evidence [][]byte) (map[string][]byte, error) {
	p, _, ok := parseResearchTree(tree)
	if !ok || len(facts)+len(evidence) > MaxTreeQuestions {
		return nil, errResearch
	}
	digest := contentdigest.Bytes(tree)
	hard := treeReadings{factsSchema, digest, []treeReading{}}
	soft := treeReadings{evidenceSchema, digest, []treeReading{}}
	for _, batch := range []struct {
		fromProject bool
		documents   [][]byte
	}{{true, facts}, {false, evidence}} {
		for _, data := range batch.documents {
			var v struct {
				Schema     string `json:"schema" strictjson:"required"`
				TreeDigest string `json:"treeDigest" strictjson:"required"`
				ID         string `json:"id" strictjson:"required"`
				Observed   int    `json:"observed" strictjson:"required"`
			}
			if !decodeResearch(data, &v) || v.Schema != "contractor.research.reading.v1" || v.TreeDigest != digest {
				return nil, errResearch
			}
			row := treeReading{ID: v.ID, Observed: v.Observed}
			if batch.fromProject && slices.ContainsFunc(p.Constraints, func(q forecast) bool { return q.ID == v.ID }) {
				hard.Rows = append(hard.Rows, row)
			} else {
				soft.Rows = append(soft.Rows, row)
			}
		}
	}
	// The frontier owns channel validation, conflicts and the forecast grammar.
	values, ok := p.bind(hard, soft)
	if !ok {
		return nil, errResearch
	}
	project := func(doc *treeReadings, questions []forecast) {
		for _, q := range questions {
			if y, found := values[q.ID]; found {
				doc.Rows = append(doc.Rows, treeReading{q.ID, y})
			}
		}
	}
	hard.Rows, soft.Rows = hard.Rows[:0], soft.Rows[:0]
	project(&hard, p.Constraints)
	for _, s := range p.Sources {
		project(&soft, s.Checks)
	}
	out := make(map[string][]byte, 2)
	for slot, doc := range map[string]treeReadings{"facts": hard, "evidence": soft} {
		data, err := json.Marshal(doc)
		if err != nil || len(data) > MaxResearchBytes {
			return nil, errResearch
		}
		out[slot] = data
	}
	return out, nil
}
