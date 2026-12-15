package runstore

import (
	"context"
	"fmt"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type SpendQuery struct {
	OwnerID, ProjectID, Group, Order, Facet, Value string
	Scope                                          string
	Days, Limit                                    int
	End                                            time.Time
	BeforeScore, BeforeTie                         string
}
type SpendTotals struct {
	Count          int64   `json:"count"`
	Amount         *string `json:"amount"`
	CompleteAmount string  `json:"completeAmount"`
	Partial        int64   `json:"partial"`
	Unavailable    int64   `json:"unavailable"`
	PricedCalls    string  `json:"pricedCalls"`
}
type SpendDay struct {
	Day       string  `json:"day"`
	Count     int64   `json:"count"`
	Amount    *string `json:"amount"`
	Previous  *string `json:"previous"`
	Succeeded *string `json:"succeeded"`
	Failed    *string `json:"failed"`
	Cancelled *string `json:"cancelled"`
}
type SpendDetail struct {
	Workflow     string    `json:"workflow"`
	ProjectName  string    `json:"projectName"`
	FinishedAt   time.Time `json:"finishedAt"`
	State        string    `json:"state"`
	Model        string    `json:"model"`
	Basis        string    `json:"basis"`
	InputTokens  *string   `json:"inputTokens,omitempty"`
	OutputTokens *string   `json:"outputTokens,omitempty"`
}

// SpendUsage contains exact known subtotals for this row's current window.
type SpendUsage struct {
	PromptCache *reporting.PromptCacheUsage `json:"promptCache,omitempty"`
	Input       *string                     `json:"inputTokens,omitempty"`
	Output      *string                     `json:"outputTokens,omitempty"`
	Total       *string                     `json:"totalTokens,omitempty"`
	Coverage    string                      `json:"coverage"`
}

type SpendRow struct {
	Usage    *SpendUsage  `json:"usage,omitempty"`
	Key      string       `json:"key"`
	Name     string       `json:"name"`
	Current  SpendTotals  `json:"current"`
	Previous SpendTotals  `json:"previous"`
	Run      *SpendDetail `json:"run,omitempty"`
	Score    string       `json:"-"`
	Tie      string       `json:"-"`
}
type SpendOverview struct {
	PromptCache  *reporting.PromptCacheUsage `json:"promptCache,omitempty"`
	Current      SpendTotals                 `json:"current"`
	Previous     SpendTotals                 `json:"previous"`
	Failed       SpendTotals                 `json:"failed"`
	Selection    SpendTotals                 `json:"selection"`
	Reported     *string                     `json:"reported"`
	Estimated    *string                     `json:"estimated"`
	ByScope      map[string]SpendTotals      `json:"byScope,omitempty"`
	Daily        []SpendDay                  `json:"daily"`
	Driver       *SpendRow                   `json:"driver,omitempty"`
	Projects     []FailureProject            `json:"projects"`
	MoreProjects bool                        `json:"moreProjects"`
	Items        []SpendRow                  `json:"items"`
}

// RunSpend reads both windows, the driver and a single breakdown page at
// one snapshot. Scores and opaque tie breakers never enter the response.
func (s *PostgresStore) RunSpend(ctx context.Context, p SpendQuery) (SpendOverview, error) {
	if err := validateOpaque("ownerID", p.OwnerID); err != nil {
		return SpendOverview{}, err
	}
	if (p.Days != 7 && p.Days != 30) || p.End.IsZero() || !pagelimit.ValidFetch(p.Limit) || (p.BeforeScore == "") != (p.BeforeTie == "") {
		return SpendOverview{}, invalidf("invalid spend window or page")
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var raw []byte
	var scores, ties []string
	err := s.db.QueryRow(ctx, spendSQL, p.OwnerID, p.Scope, p.End.UTC(), p.Days, p.ProjectID, p.Group, p.Order, p.Facet, p.Value, p.BeforeScore, p.BeforeTie, p.Limit).Scan(&raw, &scores, &ties)
	if err != nil {
		return SpendOverview{}, fmt.Errorf("read Run spend: %w", err)
	}
	var summary SpendOverview
	if err := strictjson.Decode(raw, &summary); err != nil {
		return SpendOverview{}, fmt.Errorf("decode Run spend: %w", err)
	}
	if len(scores) != len(summary.Items) || len(ties) != len(scores) {
		return SpendOverview{}, fmt.Errorf("inconsistent spend page")
	}
	for i := range summary.Items {
		summary.Items[i].Score = scores[i]
		summary.Items[i].Tie = ties[i]
	}
	return summary, nil
}
