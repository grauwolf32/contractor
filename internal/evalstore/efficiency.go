package evalstore

import (
	"context"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type EfficiencyArm struct {
	PromptCache *reporting.PromptCacheUsage `json:"promptCache,omitempty"`
	VariantID   string                      `json:"variantId"`
	Passed      int                         `json:"passed"`
	Amount      *string                     `json:"amount"`
	Median      *float64                    `json:"medianMs"`
}
type EfficiencyTotals struct {
	SuiteID    string        `json:"suiteId"`
	Count      int           `json:"count"`
	Priced     int           `json:"priced"`
	Timed      int           `json:"timed"`
	Reported   bool          `json:"reported"`
	Estimated  bool          `json:"estimated"`
	Both       int           `json:"both"`
	Lost       int           `json:"lost"`
	Gain       int           `json:"gain"`
	Miss       int           `json:"miss"`
	Unresolved int           `json:"unresolved"`
	Gaps       int           `json:"gaps"`
	A          EfficiencyArm `json:"a"`
	B          EfficiencyArm `json:"b"`
}
type EfficiencySide struct {
	Pass     *bool    `json:"pass"`
	Amount   *string  `json:"amount"`
	Priced   bool     `json:"priced"`
	Duration *float64 `json:"durationMs"`
}
type EfficiencyItem struct {
	Ordinal int            `json:"ordinal"`
	PairID  string         `json:"pairId"`
	SuiteID string         `json:"suiteId"`
	CaseID  string         `json:"caseId"`
	Sample  int            `json:"sample"`
	Outcome string         `json:"outcome"`
	A       EfficiencySide `json:"a"`
	B       EfficiencySide `json:"b"`
}
type EfficiencyPage struct {
	Total         EfficiencyTotals   `json:"total"`
	Suites        []EfficiencyTotals `json:"suites"`
	MoreSuites    bool               `json:"moreSuites"`
	FilteredCount int                `json:"filteredCount"`
	Items         []EfficiencyItem   `json:"items"`
}

func (s *Store) Efficiency(ctx context.Context, p SelectedPageParams) (EfficiencyPage, error) {
	var raw []byte
	var out EfficiencyPage
	if err := s.db.QueryRow(ctx, efficiencySQL, p.OwnerID, p.ExperimentID, p.Generation, p.SuiteID, p.Filter, p.AfterOrdinal, p.Limit+1).Scan(&raw); err != nil {
		return out, err
	}
	if err := strictjson.Decode(raw, &out); err != nil {
		return out, err
	}
	if out.Total.Count == 0 {
		return out, evaldomain.Failure("eval_not_ready")
	}
	return out, nil
}
