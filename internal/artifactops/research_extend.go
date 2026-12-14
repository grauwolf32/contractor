package artifactops

import (
	"fmt"
	"maps"
	"slices"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Local names live only within one result. New rows refer to existing
// candidates by key@revision and to additions by their local names.
type cycleAddition struct {
	Key         string          `json:"key" strictjson:"required"`
	Rule        string          `json:"rule" strictjson:"required"`
	Assumptions string          `json:"assumptions" strictjson:"required"`
	Scope       string          `json:"scope" strictjson:"required"`
	Reserve     bool            `json:"reserve" strictjson:"required"`
	Parent      string          `json:"parent,omitempty"`
	Replaces    string          `json:"replaces,omitempty"`
	Predictions predictionTable `json:"predictions" strictjson:"required"`
}

func (s *cycleState) extend(t *researchTable, r cycleDelta, actions map[string]contracts.ResearchAction) error {
	v, err := s.view()
	if err != nil || len(s.Candidates)+len(r.Candidates) > MaxRegistryVersions || len(t.Checks)+len(r.Checks) > MaxTreeQuestions {
		return errResearch
	}
	if len(s.Candidates) == 0 {
		*t = researchTable{Schema: "contractor.research.table.v1", Goal: s.Goal, Vocabulary: s.Source}
	}
	names := map[string]string{}
	versions := map[string]tableVersion{}
	for i, c := range s.Candidates {
		names[c.Key] = t.Versions[i].Key
		versions[c.Key] = t.Versions[i]
	}
	turn := s.Turn + 1
	for i, c := range r.Candidates {
		if names[c.Key] != "" || !researchID.MatchString(c.Key) || c.Predictions == nil || len(c.Predictions) != len(t.Checks) {
			return errResearch
		}
		key := fmt.Sprintf("v%d_%d", turn, i+1)
		names[c.Key] = key
		ver := tableVersion{Key: key, ID: "proposal_" + key, Revision: 1}
		if c.Parent != "" {
			parent, ok := versions[c.Parent]
			if !ok {
				return errResearch
			}
			ver.Parent = &parent.Key
		}
		if actions[r.Action].Kind == "refine" && c.Parent != r.Target && c.Replaces != r.Target {
			return errResearch
		}
		if c.Replaces != "" {
			if !slices.Contains(v.live, c.Replaces) || c.Replaces != r.Target {
				return errResearch
			}
			ver.Revision = versions[c.Replaces].Revision + 1
		}
		id := fmt.Sprintf("%s@%d", key, ver.Revision)
		t.Versions = append(t.Versions, ver)
		s.Candidates = append(s.Candidates, cycleCandidate{Key: id, Rule: c.Rule, Assumptions: c.Assumptions, Scope: c.Scope, Producer: fmt.Sprintf("slot_%d", turn), Local: c.Key, Reserve: c.Reserve, Introduced: turn, Replaces: c.Replaces})
		for j, q := range t.Checks {
			p, ok := c.Predictions[q.ID]
			if !ok {
				return errResearch
			}
			t.Checks[j].Predictions[key] = p
		}
		s.offer(actions, id, func(a contracts.ResearchAction) bool {
			return c.Reserve && a.Kind == "expand" || !c.Reserve && a.Kind == "refine"
		})
	}
	for _, q := range r.Checks {
		// Only a previously pinned row may grant a reliable constraint.
		if q.Channel != "evidence" || len(q.Predictions) != len(names) {
			return errResearch
		}
		cells := map[string]prediction{}
		for alias, p := range q.Predictions {
			k, ok := names[alias]
			if !ok {
				return errResearch
			}
			cells[k] = p
		}
		q.Predictions = cells
		t.Checks = append(t.Checks, q)
		s.offer(actions, q.ID+"@1", contracts.ResearchAction.Verification)
	}
	// Validate the producer's complete forecasts before masking observed
	// cells, including the first table built from an empty pool.
	t.Registry, _ = contentdigest.JSON(t.Versions)
	t.Rules, _ = contentdigest.JSON(s.Candidates)
	t.Menu, _ = contentdigest.JSON(t.Checks)
	if !t.valid() {
		return errResearch
	}
	// The original proposal remains in the retained result. A prediction
	// fitted after seeing an answer cannot earn retrospective support.
	for i, q := range t.Checks {
		if v.known[q.ID+"@1"] {
			for _, c := range r.Candidates {
				why := "proposed after observation"
				t.Checks[i].Predictions[names[c.Key]] = prediction{Unknown: &why}
			}
		}
	}
	if len(r.Candidates) > 0 {
		s.Incumbent = v.leader
	}
	t.Menu, _ = contentdigest.JSON(t.Checks)
	return nil
}

func (s *cycleState) offer(actions map[string]contracts.ResearchAction, target string, accept func(contracts.ResearchAction) bool) {
	for _, alias := range slices.Sorted(maps.Keys(actions)) {
		if accept(actions[alias]) && !slices.ContainsFunc(s.Menu, func(c cycleChoice) bool { return c.Action == alias && c.Target == target }) {
			s.Menu = append(s.Menu, cycleChoice{Action: alias, Target: target})
		}
	}
}
