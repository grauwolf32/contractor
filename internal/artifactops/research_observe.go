package artifactops

import (
	"bytes"
	"encoding/json"
	"slices"
)

type researchMeasurement struct {
	Schema   string `json:"schema" strictjson:"required"`
	ID       string `json:"id" strictjson:"required"`
	Observed int    `json:"observed" strictjson:"required"`
}

// ObserveResearch appends the measured value with the originally offered vector.
// Domain interpretation and execution belong to the measurement's producer.
func ObserveResearch(proposals, decision, measurement []byte) ([]byte, error) {
	var p proposalSet
	var d probeDecision
	var m researchMeasurement
	if !decodeResearch(proposals, &p) || !decodeResearch(decision, &d) || !decodeResearch(measurement, &m) {
		return nil, errResearch
	}
	expected, err := p.selectCheck(d.Strategy)
	if err != nil {
		return nil, err
	}
	actual, err := json.Marshal(d)
	if err != nil || !bytes.Equal(actual, expected) || d.Kind != "observe" || m.Schema != "contractor.research.measurement.v1" || m.ID != d.Choice {
		return nil, errResearch
	}
	return p.recordObservation(d.Choice, m.Observed)
}

// Keep the vector from the verified proposal. The caller supplies only
// the measured value for the exact check selected by the policy.
func (p proposalSet) recordObservation(id string, value int) ([]byte, error) {
	if len(p.Observations) >= maxObservations || !validMeasurement(value) {
		return nil, errResearch
	}
	index := slices.IndexFunc(p.Checks, func(q forecast) bool { return q.ID == id })
	if index < 0 {
		return nil, errResearch
	}
	selected := p.Checks[index]
	p.Observations = append(p.Observations, observation{ID: selected.ID, Predictions: selected.Predictions, Observed: value})
	p.Checks = slices.Delete(p.Checks, index, index+1)
	if _, err := p.rank(); err != nil {
		return nil, err
	}
	return researchJSON(p)
}
