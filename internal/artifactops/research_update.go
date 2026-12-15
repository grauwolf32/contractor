package artifactops

import (
	"bytes"
	"encoding/json"
	"math/big"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// ResearchExecution comes from the successful, immutable Scheduler path.
// No part of this witness is read from the action's response.
type ResearchExecution struct {
	Selection, Execution, Action string
	Policy                       contracts.ResearchPolicy
	Actions                      map[string]contracts.ResearchAction
	Before, After                reporting.RunTokenBalance
}

type cycleTrace struct {
	State      contracts.ExactArtifact   `json:"state"`
	Decision   contracts.ArtifactRef     `json:"decision"`
	Result     contracts.ExactArtifact   `json:"result"`
	Selection  string                    `json:"selection"`
	Execution  string                    `json:"execution"`
	Action     string                    `json:"action"`
	Target     string                    `json:"target"`
	Kind       string                    `json:"kind"`
	Reason     string                    `json:"reason"`
	Balance    reporting.RunTokenBalance `json:"balance"`
	Revision   int                       `json:"readingRevision,omitempty"`
	Assessment map[string]string         `json:"assessment,omitempty"`
}

type cycleSeed struct {
	Tree       contracts.ExactArtifact `json:"tree"`
	Selection  contracts.ExactArtifact `json:"selection"`
	Comparison contracts.ExactArtifact `json:"comparison"`
}

type cycleDelta struct {
	Schema     string          `json:"schema" strictjson:"required"`
	Turn       int             `json:"turn" strictjson:"required"`
	Action     string          `json:"action" strictjson:"required"`
	Target     string          `json:"target" strictjson:"required"`
	Kind       string          `json:"kind" strictjson:"required"`
	Reason     string          `json:"reason" strictjson:"required"`
	Observed   json.RawMessage `json:"observed,omitempty"`
	Candidates []cycleAddition `json:"candidates,omitempty"`
	Checks     []tableCheck    `json:"checks,omitempty"`
}

func exactResearch(in Input, limit int) bool {
	return len(in.Data) <= limit && in.Exact.Validate() == nil &&
		in.Exact.Verify(contracts.ExactContent(in.Exact.Ref, "application/json", in.Data)) == nil
}

// SeedResearch imports one complete authorized comparison. It is not a
// measurement, spends no turn, and cannot be used to replace a running pool.
func SeedResearch(in map[string]Input, facts, evidence [][]byte) ([]byte, error) {
	state, tree, source := in["state"], in["tree"], in["source"]
	var s cycleState
	var t researchTable
	if !exactResearch(state, MaxResearchStateBytes) || !exactResearch(source, MaxResearchBytes) ||
		!exactResearch(tree, MaxResearchBytes) || !exactResearch(in["selection"], MaxResearchBytes) ||
		!exactResearch(in["comparison"], MaxResearchBytes) || !utf8.Valid(state.Data) ||
		strictjson.DecodeNonNull(state.Data, &s) != nil || s.Turn != 0 || s.Seed != nil || len(s.Observations) != 0 ||
		s.Source != source.Exact.Digest || !bytes.Equal(s.Table, tree.Data) || !decodeResearch(tree.Data, &t) {
		return nil, errResearch
	}
	if _, err := s.view(); err != nil {
		return nil, err
	}
	data, err := CompareResearch(tree.Data, facts, evidence)
	if err != nil || !bytes.Equal(data, in["comparison"].Data) {
		return nil, errResearch
	}
	answers, ok := t.bindAnswers(tree.Exact.Digest, facts, evidence)
	if !ok {
		return nil, errResearch
	}
	s.Seed = &cycleSeed{tree.Exact, in["selection"].Exact, in["comparison"].Exact}
	for _, q := range t.Checks {
		if y, seen := answers[q.ID]; seen {
			raw, _ := json.Marshal(y)
			s.Observations = append(s.Observations, tableAnswer{"contractor.research.answer.v1", tree.Exact.Digest, q.ID, raw})
		}
	}
	return s.encode(t)
}

// UpdateResearch replays the choice before consuming a single typed delta.
// A successful final action is accounted even if the remaining balance is zero.
func UpdateResearch(in map[string]Input, w ResearchExecution) ([]byte, error) {
	state, decision, result := in["state"], in["decision"], in["result"]
	var d nextDecision
	var r cycleDelta
	if !exactResearch(decision, MaxResearchBytes) || !exactResearch(result, MaxResearchBytes) ||
		!decodeResearch(result.Data, &r) || r.Schema != "contractor.research.result.v1" || !explanation(r.Reason) ||
		w.Before.Validate() != nil || w.After.Validate() != nil || w.Before.MaxTotalTokens != w.After.MaxTotalTokens ||
		w.Before.VerificationReserve != w.After.VerificationReserve || !contracts.ValidResourceID(w.Selection) ||
		!contracts.ValidResourceID(w.Execution) || w.Selection == w.Execution {
		return nil, errResearch
	}
	start, _ := new(big.Int).SetString(w.Before.Spent, 10)
	end, _ := new(big.Int).SetString(w.After.Spent, 10)
	expected, err := NextResearch(state, in["source"], w.Policy, w.Actions, w.Before)
	if err != nil || !bytes.Equal(expected, decision.Data) || json.Unmarshal(expected, &d) != nil ||
		d.Kind != "execute" || w.Action != d.Action || r.Action != d.Action || r.Turn != d.Turn || r.Target != d.Target ||
		end.Cmp(start) < 0 || (d.Reserve == 0 && end.Cmp(start) != 0) {
		return nil, errResearch
	}
	var s cycleState
	var t researchTable
	if strictjson.DecodeNonNull(state.Data, &s) != nil || (s.Table != nil && !decodeResearch(s.Table, &t)) {
		return nil, errResearch
	}
	// NextResearch has already rejected conflicting reuse. Normalize
	// identical copies before looking up the active reading to correct.
	seen := map[string]bool{}
	unique := s.Observations[:0]
	for _, o := range s.Observations {
		if !seen[o.ID] {
			unique = append(unique, o)
			seen[o.ID] = true
		}
	}
	s.Observations = unique
	trace := &cycleTrace{State: state.Exact, Decision: decision.Exact.Ref, Result: result.Exact, Selection: w.Selection,
		Execution: w.Execution, Action: r.Action, Target: r.Target, Kind: r.Kind, Reason: r.Reason, Balance: w.After}
	record := cycleRecord{Decision: decision.Exact.Digest, Attempt: d.Attempt, Trace: trace}
	if err := s.applyResult(&t, d, r, w.Actions, &record); err != nil {
		return nil, err
	}
	s.History = append(s.History, record)
	s.Turn++
	return s.encode(t)
}

// The caller has replayed the decision and checked the exact result.
// Only the action's declared result kind may change the pool.
func (s *cycleState) applyResult(t *researchTable, d nextDecision, r cycleDelta, actions map[string]contracts.ResearchAction, record *cycleRecord) error {
	var err error
	a := actions[r.Action]
	if r.Kind != "candidates" && (r.Candidates != nil || r.Checks != nil) || r.Kind != "reading" && r.Observed != nil {
		return errResearch
	}
	switch r.Kind {
	case "inconclusive":
		// Preserve the attempt, without a vote or a fresh identity.
	case "reading":
		if !a.Verification() || scalar(r.Observed) == nil {
			return errResearch
		}
		record.Productive, err = s.measure(*t, d, r, a.Kind, record.Trace)
	case "activate":
		if a.Kind != "expand" {
			return errResearch
		}
		for i, c := range s.Candidates {
			if c.Key == d.Target && c.Reserve {
				s.Candidates[i].Reserve = false
				record.Productive = true
			}
		}
		if !record.Productive {
			return errResearch
		}
	case "candidates":
		if a.Kind != "explore" && a.Kind != "refine" {
			return errResearch
		}
		if len(r.Candidates)+len(r.Checks) > 0 {
			err = s.extend(t, r, actions)
			record.Productive = true
		}
	default:
		return errResearch
	}
	return err
}

func (s *cycleState) measure(t researchTable, d nextDecision, r cycleDelta, kind string, tr *cycleTrace) (bool, error) {
	id := strings.TrimSuffix(d.Target, "@1")
	y := scalar(r.Observed)
	revision := 1
	index := -1
	for i, answer := range s.Observations {
		if answer.ID == id {
			if kind != "reread" {
				return false, errResearch
			}
			if scalar(answer.Observed) == y {
				return false, nil
			}
			index = i
			revision = 2
		}
	}
	if (kind == "reread") != (index >= 0) {
		return false, errResearch
	}
	for _, past := range s.History {
		if p := past.Trace; p != nil && p.Target == d.Target && p.Revision > 0 {
			revision = p.Revision + 1
		}
	}
	tr.Revision = revision
	answer := tableAnswer{"contractor.research.answer.v1", contentdigest.Bytes(s.Table), id, r.Observed}
	if index < 0 {
		s.Observations = append(s.Observations, answer)
	} else {
		s.Observations[index] = answer
	}
	tr.Assessment = map[string]string{}
	for k, p := range d.Predictions {
		switch {
		case p.Outside != nil:
			tr.Assessment[k] = "outside"
		case p.Unknown != nil:
			tr.Assessment[k] = "unknown"
		case scalar(p.Value) == y:
			tr.Assessment[k] = "match"
		default:
			tr.Assessment[k] = "conflict"
		}
	}
	// A soft mismatch changes only ranking. Recompute supersession from
	// the active constraints, so a correction can restore the old version.
	hard := map[string]bool{}
	for _, q := range t.Checks {
		hard[q.ID] = q.Channel == "fact"
	}
	for i := range s.Candidates {
		s.Candidates[i].SupersededBy = ""
	}
	for _, c := range s.Candidates {
		if c.Replaces == "" || c.Reserve {
			continue
		}
		proved, rejected := false, false
		for _, o := range s.Observations {
			if !hard[o.ID] {
				continue
			}
			cells := func(k string) any {
				key, _, _ := strings.Cut(k, "@")
				for _, q := range t.Checks {
					if q.ID == o.ID {
						return scalar(q.Predictions[key].Value)
					}
				}
				return nil
			}
			now, prior := cells(c.Key), cells(c.Replaces)
			if now != nil && now != scalar(o.Observed) {
				rejected = true
			}
			if now == scalar(o.Observed) && prior != nil && now != prior {
				proved = true
			}
		}
		if proved && !rejected {
			for j, old := range s.Candidates {
				if old.Key == c.Replaces && old.SupersededBy == "" {
					s.Candidates[j].SupersededBy = c.Key
				}
			}
		}
	}
	if prior := scalar(d.Predictions[s.Incumbent].Value); prior != nil {
		if hard[id] && prior != y {
			s.Incumbent = ""
		}
		if index < 0 {
			for _, p := range d.Predictions {
				if x := scalar(p.Value); x != nil && x != prior {
					s.Incumbent = ""
				}
			}
		}
	}
	return true, nil
}

func (s *cycleState) encode(t researchTable) ([]byte, error) {
	if len(s.Candidates) > 0 {
		raw, err := researchJSON(t)
		if err != nil {
			return nil, err
		}
		s.Table = raw
		// JSON embedding can change whitespace. The exact original is
		// retained by the seed or previous-state link.
		pin := contentdigest.Bytes(raw)
		for i := range s.Observations {
			s.Observations[i].TreeDigest = pin
		}
	}
	if _, err := s.view(); err != nil {
		return nil, err
	}
	data, err := json.Marshal(s)
	if err != nil || len(data) > MaxResearchStateBytes {
		return nil, errResearch
	}
	return data, nil
}
