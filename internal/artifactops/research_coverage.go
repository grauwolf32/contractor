package artifactops

import "strings"

// Each citation is relative to the decision's exact state. The trace and
// check together bind the result revision, its original decision, forecasts,
// source group and charge. Keeping indices avoids duplicating large payloads.
type coverageCheck struct {
	ID       string `json:"id"`
	Group    string `json:"group"`
	Channel  string `json:"channel"`
	Turn     int    `json:"turn,omitempty"`
	Revision int    `json:"revision,omitempty"`
	Result   string `json:"resultDigest,omitempty"`
	Status   string `json:"status"`
}
type coverageVerdict struct {
	Verdict     string          `json:"verdict"`
	Candidate   *cycleCandidate `json:"candidate,omitempty"`
	Checks      []coverageCheck `json:"checks"`
	Limitations []string        `json:"limitations"`
}

// Only the first observation establishes prospectivity. Corrections replace
// its value, but can never convert a later proposal into a prior forecast.
func (s cycleState) coverage(pins map[string]string, input bool) (*coverageVerdict, error) {
	if s.Seed != nil || input != (s.Turn == 0) || input && (len(s.Observations) > 0 || s.Incumbent != "") {
		return nil, errResearch
	}
	first := map[string]int{}
	latest := map[string]int{}
	for i, h := range s.History {
		tr := h.Trace
		if tr == nil || tr.State.Validate() != nil || tr.Result.Validate() != nil || tr.Balance.Validate() != nil {
			return nil, errResearch
		}
		if tr.Revision == 0 {
			continue
		}
		id := strings.TrimSuffix(tr.Target, "@1")
		if tr.Kind != "reading" || tr.Target != id+"@1" || tr.Assessment == nil || !h.Productive {
			return nil, errResearch
		}
		if first[id] == 0 {
			first[id] = i + 1
		}
		latest[id] = i + 1
	}
	observed := map[string]any{}
	for _, o := range s.Observations {
		if latest[o.ID] == 0 || observed[o.ID] != nil {
			return nil, errResearch
		}
		observed[o.ID] = scalar(o.Observed)
	}
	if len(observed) != len(latest) {
		return nil, errResearch
	}
	e := &coverageVerdict{Verdict: "insufficient_evidence", Checks: []coverageCheck{}, Limitations: []string{"tested_conditions_only", "declared_origins", "untested_exceptions_open"}}
	if len(s.Candidates) == 0 {
		e.Verdict = "no_fit"
		return e, nil
	}
	var t researchTable
	if !decodeResearch(s.Table, &t) {
		return nil, errResearch
	}
	complete := true
	// An unapproved hard constraint cannot be silently ignored, and a soft
	// measurement cannot fill an authorized slot.
	facts := 0
	for _, q := range t.Checks {
		turn := latest[q.ID]
		c := coverageCheck{ID: q.ID, Group: q.Group, Channel: q.Channel, Turn: turn, Status: "open"}
		if turn > 0 {
			tr := s.History[turn-1].Trace
			c.Revision = tr.Revision
			c.Result = tr.Result.Digest
			c.Status = "observed"
		}
		e.Checks = append(e.Checks, c)
		if q.Channel == "fact" {
			if pins[q.ID] != q.Group {
				return nil, errResearch
			}
			facts++
			complete = complete && turn != 0
		} else if pins[q.ID] != "" {
			return nil, errResearch
		}
	}
	if facts != len(pins) || len(s.Candidates) != 4 {
		e.Verdict = "outside_calibration"
		return e, nil
	}
	// Count independent refutations of each rival, never the number of copies.
	// All four rules must be comparable on every required check.
	viable := []int{}
	enough := true
	for i, c := range s.Candidates {
		if c.Scope != s.Candidates[0].Scope || c.Reserve || c.SupersededBy != "" {
			e.Verdict = "outside_calibration"
			return e, nil
		}
		against := map[string]bool{}
		for _, q := range t.Checks {
			if q.Channel != "fact" {
				continue
			}
			forecast := scalar(q.Predictions[t.Versions[i].Key].Value)
			if forecast == nil || len(q.Outcomes) > 3 {
				e.Verdict = "outside_calibration"
				return e, nil
			}
			if latest[q.ID] == 0 {
				continue
			}
			if c.Introduced >= first[q.ID] {
				e.Verdict = "not_prospective"
				return e, nil
			}
			status := "match"
			if observed[q.ID] != forecast {
				status = "conflict"
				against[q.Group] = true
			}
			if s.History[latest[q.ID]-1].Trace.Assessment[c.Key] != status {
				return nil, errResearch
			}
		}
		if len(against) == 0 {
			viable = append(viable, i)
		} else if len(against) < 2 {
			enough = false
		}
	}
	if len(viable) == 0 {
		e.Verdict = "no_fit"
		return e, nil
	}
	if len(viable) > 1 {
		e.Verdict = "tie"
		return e, nil
	}
	i := viable[0]
	if complete && enough {
		e.Candidate = &s.Candidates[i]
		e.Verdict = "supported"
	}
	for j, q := range t.Checks {
		p := q.Predictions[t.Versions[i].Key]
		c := &e.Checks[j]
		switch {
		case p.Outside != nil:
			c.Status = "outside"
		case p.Unknown != nil:
			c.Status = "unknown"
		case c.Turn == 0:
			c.Status = "open"
		case s.Candidates[i].Introduced >= first[q.ID]:
			c.Status = "not_prospective"
		case scalar(p.Value) != observed[q.ID]:
			c.Status = "conflict"
		default:
			c.Status = "match"
		}
	}
	return e, nil
}

func (d *nextDecision) supported() bool {
	if d.Evidence == nil || d.Evidence.Verdict != "supported" {
		return false
	}
	d.Outcome = "accept"
	d.Phase = "assessment"
	return true
}
