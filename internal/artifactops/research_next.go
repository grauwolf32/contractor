package artifactops

import (
	"cmp"
	"crypto/sha256"
	bin "encoding/binary"
	"encoding/json"
	"slices"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type rankedAction struct {
	Action   string `json:"action"`
	Target   string `json:"target"`
	Reason   string `json:"reason"`
	Tokens   int64  `json:"tokens"`
	Priority int    `json:"priority"`
	index    int
}
type nextDecision struct {
	Evidence    *coverageVerdict          `json:"evidence,omitempty"`
	Schema      string                    `json:"schema"`
	Turn        int                       `json:"turn"`
	Kind        string                    `json:"kind"`
	Outcome     string                    `json:"outcome,omitempty"`
	Action      string                    `json:"action,omitempty"`
	ActionKind  string                    `json:"actionKind,omitempty"`
	Target      string                    `json:"target,omitempty"`
	Reason      string                    `json:"reason"`
	Phase       string                    `json:"phase"`
	Policy      contracts.ResearchPolicy  `json:"policy"`
	Balance     reporting.RunTokenBalance `json:"balance"`
	State       contracts.ExactArtifact   `json:"state"`
	Source      contracts.ExactArtifact   `json:"source"`
	Menu        string                    `json:"menuDigest"`
	Attempt     string                    `json:"attemptDigest,omitempty"`
	Reserve     int64                     `json:"requestedTokens"`
	Predictions predictionTable           `json:"predictions,omitempty"`
	Ranking     []rankedAction            `json:"ranking"`
}

func (v poolView) eligible(c cycleChoice, a contracts.ResearchAction, b reporting.RunTokenBalance, key string) (string, error) {
	if !a.Valid() {
		return "", errResearch
	}
	if a.Verification() {
		if len(v.live) == 0 && a.Kind != "reread" {
			return "empty_pool", nil
		}
		switch a.Kind {
		case "discriminate":
			if !v.separates(c.Predictions) {
				return "no_split", nil
			}
		case "falsify":
			if v.leader == "" || c.Predictions[v.leader].Value == nil {
				return "no_testable_leader", nil
			}
		case "reread":
			if !v.known[c.Target] {
				return "missing_original", nil
			}
		}
		if a.Kind != "reread" && v.known[c.Target] {
			return "already_observed", nil
		}
		anyTestable := false
		if a.Kind == "reread" {
			for _, p := range c.Predictions {
				anyTestable = anyTestable || p.Value != nil
			}
		}
		for _, k := range v.live {
			if c.Predictions[k].Value != nil {
				anyTestable = true
				break
			}
		}
		if !anyTestable {
			return "unknown", nil
		}
	} else {
		if a.Kind == "refine" && !slices.Contains(v.live, c.Target) {
			return "inactive_target", nil
		}
		if a.Kind == "expand" && !slices.Contains(v.reserve, c.Target) {
			return "no_reserve", nil
		}
	}
	if v.blocked[key] {
		return "no_progress", nil
	}
	if a.Tokens > b.Available || !a.Verification() && a.Tokens > b.AvailableForGeneration {
		return "budget", nil
	}
	return "", nil
}

func (v poolView) priority(p contracts.ResearchPolicy, turn int, c cycleChoice, a contracts.ResearchAction) (int, string) {
	switch p.Strategy {
	case "round-robin@1":
		return 1, "declared_order"
	case "explore-verify@1":
		if (turn < p.Cutoff) != a.Verification() {
			return 2, "phase_cutoff"
		}
		return 1, "phase_fallback"
	case "greedy@1", "epsilon-greedy@1":
		if v.leader != "" && (c.Target == v.leader || c.Predictions[v.leader].Value != nil) {
			return 2, "leader"
		}
		return 1, "declared_order"
	case "adaptive@1":
		switch {
		case len(v.live) == 0 && a.Kind == "reread":
			return 7, "recheck_exclusion"
		case len(v.live) == 0 && a.Kind == "expand":
			return 7, "restore_reserve"
		case len(v.live) == 0 && a.Kind == "explore":
			return 6, "open_pool"
		case a.Verification() && v.separates(c.Predictions):
			return 5, "split_classes"
		case v.leader != "" && c.Predictions[v.leader].Value != nil && a.Kind == "falsify":
			return 4, "challenge_leader"
		case v.leader != "" && c.Predictions[v.leader].Value != nil:
			return 3, "fresh_prediction"
		case a.Kind == "expand":
			return 2, "restore_reserve"
		case !a.Verification():
			return 1, "seek_alternative"
		}
		return 0, "no_useful_check"
	}
	return 0, "unknown_strategy"
}

// NextResearch sees only the frozen state, its authorized material, and
// server-owned policy, action table and accounting. It cannot call a Worker.
func NextResearch(state, source Input, policy contracts.ResearchPolicy, actions map[string]contracts.ResearchAction, balance reporting.RunTokenBalance) ([]byte, error) {
	var s cycleState
	if !exactResearch(state, MaxResearchStateBytes) || !exactResearch(source, MaxResearchBytes) ||
		!utf8.Valid(state.Data) || strictjson.DecodeNonNull(state.Data, &s) != nil || balance.Validate() != nil || len(actions) > 8 || s.Source != source.Exact.Digest {
		return nil, errResearch
	}
	v, err := s.view()
	if err != nil {
		return nil, err
	}
	menu, _ := contentdigest.JSON([]any{s.Menu, actions})
	d := nextDecision{Schema: "contractor.research.next.v1", Kind: "stop", Outcome: "abstain", Turn: s.Turn, Reason: "exhausted", Phase: "abstain", Policy: policy, State: state.Exact, Source: source.Exact, Balance: balance, Menu: menu, Ranking: []rankedAction{}}
	pins, ok := policy.Coverage()
	if !ok {
		return nil, errResearch
	}
	if pins != nil {
		d.Evidence, err = s.coverage(pins, state.Exact.Ref.Namespace == "inputs")
		if err != nil {
			return nil, err
		}
	}
	if policy.Mode == "finish" {
		d.supported()
		d.Reason = "finish"
		return researchJSON(d)
	}
	if policy.Mode != "choose" || len(actions) == 0 {
		return nil, errResearch
	}
	if len(v.live) == 0 {
		d.Reason = "empty_pool"
	} else if len(s.Menu) > 0 {
		d.Reason = "insufficient_evidence"
	}
	eligible, err := d.rankActions(&s, v, actions)
	if err != nil {
		return nil, err
	}
	if d.supported() {
		d.Reason = "evidence"
	} else if s.Turn == 16 {
		d.Reason = "turn_limit"
	} else if eligible > 0 {
		if policy.Strategy == "epsilon-greedy@1" {
			// Keep randomized action ordering independent of the exit criterion.
			actionPolicy := policy
			actionPolicy.Evidence, actionPolicy.Calibration, actionPolicy.Origins = "", "", ""
			bytes, _ := json.Marshal([]any{actionPolicy, s.Turn, d.State.Digest, menu})
			random := sha256.Sum256(bytes)
			if bin.BigEndian.Uint64(random[:8])%1000000 < uint64(policy.Epsilon) {
				index := int(bin.BigEndian.Uint64(random[8:16]) % uint64(eligible))
				d.Ranking[index].Priority = 3
				d.Ranking[index].Reason = "seeded_exploration"
				chosen := d.Ranking[index]
				copy(d.Ranking[1:index+1], d.Ranking[:index])
				d.Ranking[0] = chosen
			}
		}
		top := d.Ranking[0]
		c := s.Menu[top.index]
		a := actions[c.Action]
		d.Kind = "execute"
		d.Outcome = ""
		d.Action = c.Action
		d.ActionKind = a.Kind
		d.Target = c.Target
		d.Reason = top.Reason
		d.Reserve = a.Tokens
		d.Phase = "search"
		if a.Verification() {
			d.Phase = "verification"
		}
		d.Attempt = s.attempt(c, a.Kind, v.evidence)
		d.Predictions = c.Predictions
	} else if d.Evidence != nil && d.Reason == "insufficient_evidence" {
		d.Reason = "no_discriminator"
	}
	return researchJSON(d)
}

// Resolve frozen rows and rank only the actions offered by the Workflow.
// Exit criteria and the final choice are evaluated by the caller.
func (d *nextDecision) rankActions(s *cycleState, v poolView, actions map[string]contracts.ResearchAction) (int, error) {
	eligible := 0
	for i, c := range s.Menu {
		a, ok := actions[c.Action]
		if !ok {
			return 0, errResearch
		}
		if a.Verification() {
			row, exists := v.rows[c.Target]
			if !exists {
				return 0, errResearch
			}
			c.Predictions = row
			s.Menu[i] = c
		}
		why, err := v.eligible(c, a, d.Balance, s.attempt(c, a.Kind, v.evidence))
		if err != nil {
			return 0, err
		}
		row := rankedAction{Action: c.Action, Target: c.Target, Tokens: a.Tokens, index: i, Reason: why}
		if why == "" {
			row.Priority, row.Reason = v.priority(d.Policy, s.Turn, c, a)
			if row.Reason == "unknown_strategy" {
				return 0, errResearch
			}
			if row.Priority > 0 {
				eligible++
			}
		} else if why == "budget" {
			d.Reason = "budget"
		}
		d.Ranking = append(d.Ranking, row)
	}
	// Begin a round at its declared slot, then skip unavailable entries.
	if len(d.Ranking) > 1 && d.Policy.Strategy == "round-robin@1" {
		offset := s.Turn % len(d.Ranking)
		d.Ranking = slices.Concat(d.Ranking[offset:], d.Ranking[:offset])
	}
	slices.SortStableFunc(d.Ranking, func(a, b rankedAction) int { return cmp.Compare(b.Priority, a.Priority) })
	return eligible, nil
}
