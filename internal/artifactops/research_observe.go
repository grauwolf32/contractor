package artifactops

import (
	"bytes"
	"encoding/json"
	"slices"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type researchMeasurement struct {
	Schema   string `json:"schema" strictjson:"required"`
	ID       string `json:"id" strictjson:"required"`
	Observed int    `json:"observed" strictjson:"required"`
}

// ObserveResearch appends the measured value with the originally offered vector.
// Domain interpretation and execution belong to the measurement's producer.
func ObserveResearch(proposals, decision, measurement []byte) ([]byte, error) {
	for _, data := range [][]byte{proposals, decision, measurement} {
		if len(data) > MaxResearchBytes || !utf8.Valid(data) {
			return nil, errResearch
		}
	}
	var p proposalSet
	var d probeDecision
	var m researchMeasurement
	if strictjson.DecodeNonNull(proposals, &p) != nil || strictjson.DecodeNonNull(decision, &d) != nil || strictjson.DecodeNonNull(measurement, &m) != nil {
		return nil, errResearch
	}
	expected, err := SelectResearch(proposals, d.Strategy)
	if err != nil {
		return nil, err
	}
	actual, err := json.Marshal(d)
	if err != nil || !bytes.Equal(actual, expected) || d.Kind != "observe" || len(p.Observations) >= 8 ||
		m.Schema != "contractor.research.measurement.v1" || m.ID != d.Choice || m.Observed < 0 || m.Observed > 1_000_000 {
		return nil, errResearch
	}
	index := slices.IndexFunc(p.Checks, func(q forecast) bool { return q.ID == m.ID })
	if index < 0 {
		return nil, errResearch
	}
	selected := p.Checks[index]
	p.Observations = append(p.Observations, observation{ID: selected.ID, Predictions: selected.Predictions, Observed: m.Observed})
	p.Checks = slices.Delete(p.Checks, index, index+1)
	if _, err = p.rank(); err != nil {
		return nil, err
	}
	out, err := json.Marshal(p)
	if err != nil || len(out) > MaxResearchBytes {
		return nil, errResearch
	}
	return out, nil
}
