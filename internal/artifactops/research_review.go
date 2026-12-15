package artifactops

import (
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type evidenceRow struct {
	ID       string                   `json:"id"`
	Group    string                   `json:"originGroup"`
	Measured bool                     `json:"measured"`
	Source   *contracts.ExactArtifact `json:"readingRef"`
	Cells    []string                 `json:"cells"`
}

type reviewEvidence struct {
	Schema   string                  `json:"schema"`
	State    contracts.ExactArtifact `json:"state"`
	Versions []string                `json:"versions"`
	Rows     []evidenceRow           `json:"rows"`
}

func (p prediction) assess(observed any, measured bool) string {
	switch {
	case p.Outside != nil:
		return "outside"
	case p.Unknown != nil:
		return "unknown"
	case !measured:
		return "unmeasured"
	case scalar(p.Value) == observed:
		return "match"
	default:
		return "conflict"
	}
}

// ReviewEvidence binds the unranked comparison to the exact input. Only
// descriptors of recorded readings may leave the history. They grant no read
// authority and never substitute for the producer's origin group.
func ReviewEvidence(state Input) ([]byte, error) {
	var s cycleState
	if !exactResearch(state, MaxResearchStateBytes) || !utf8.Valid(state.Data) || strictjson.DecodeNonNull(state.Data, &s) != nil {
		return nil, errResearch
	}
	pool, err := s.view()
	if err != nil {
		return nil, err
	}
	out := reviewEvidence{Schema: "contractor.research.evidence-table.v1", State: contracts.ExactArtifact{Ref: state.Exact.Ref, Digest: state.Exact.Digest}, Versions: []string{}, Rows: []evidenceRow{}}
	for _, c := range s.Candidates {
		out.Versions = append(out.Versions, c.Key)
	}
	observations := map[string]any{}
	for _, a := range s.Observations {
		if _, ok := observations[a.ID]; ok {
			return nil, errResearch
		}
		observations[a.ID] = scalar(a.Observed)
	}
	sources := map[string]*contracts.ExactArtifact{}
	for _, entry := range s.History {
		tr := entry.Trace
		if tr == nil || tr.Revision == 0 {
			continue
		}
		id, ok := strings.CutSuffix(tr.Target, "@1")
		if !ok || observations[id] == nil || tr.Revision < 1 || tr.Result.Validate() != nil {
			return nil, errResearch
		}
		sources[id] = &tr.Result
	}
	for _, q := range pool.checks {
		y, seen := observations[q.ID]
		row := evidenceRow{ID: q.ID, Group: q.Group, Measured: seen, Source: sources[q.ID]}
		predictions := pool.rows[q.ID+"@1"]
		for _, k := range out.Versions {
			row.Cells = append(row.Cells, predictions[k].assess(y, seen))
		}
		out.Rows = append(out.Rows, row)
	}
	return researchJSON(out)
}
