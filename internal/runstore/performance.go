package runstore

import (
	"context"
	"fmt"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type PerformanceQuery SpendQuery
type TimingTotals struct {
	Count   int64    `json:"count"`
	Timed   int64    `json:"timed"`
	Before  *float64 `json:"beforeMs"`
	After   *float64 `json:"afterMs"`
	Elapsed *float64 `json:"elapsedMs"`
	P90     *float64 `json:"p90Ms"`
}
type TimingDay struct {
	Day   string       `json:"day"`
	Stats TimingTotals `json:"stats"`
}
type TimingRun struct {
	CreatedAt   time.Time  `json:"createdAt"`
	StartedAt   *time.Time `json:"startedAt,omitempty"`
	FinishedAt  time.Time  `json:"finishedAt"`
	State       string     `json:"state"`
	ProjectName string     `json:"projectName"`
}
type TimingRow struct {
	Key      string        `json:"key"`
	Name     string        `json:"name"`
	Current  *TimingTotals `json:"current,omitempty"`
	Previous *TimingTotals `json:"previous,omitempty"`
	Run      *TimingRun    `json:"run,omitempty"`
	Score    string        `json:"-"`
	Tie      string        `json:"-"`
}
type PerformanceOverview struct {
	Current      TimingTotals            `json:"current"`
	Previous     TimingTotals            `json:"previous"`
	Selected     int64                   `json:"selected"`
	ByScope      map[string]TimingTotals `json:"byScope,omitempty"`
	Daily        []TimingDay             `json:"daily"`
	Driver       *TimingRow              `json:"driver,omitempty"`
	Projects     []FailureProject        `json:"projects"`
	MoreProjects bool                    `json:"moreProjects"`
	Items        []TimingRow             `json:"items"`
}

// RunPerformance reads both windows, the driver and a single breakdown page at
// one snapshot. Scores and opaque tie breakers never enter the response.
func (s *PostgresStore) RunPerformance(ctx context.Context, p PerformanceQuery) (PerformanceOverview, error) {
	if err := validateOpaque("ownerID", p.OwnerID); err != nil {
		return PerformanceOverview{}, err
	}
	if (p.Days != 7 && p.Days != 30) || p.End.IsZero() || !pagelimit.ValidFetch(p.Limit) || (p.BeforeScore == "") != (p.BeforeTie == "") {
		return PerformanceOverview{}, invalidf("invalid performance window or page")
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var raw []byte
	var scores, ties []string
	err := s.db.QueryRow(ctx, performanceSQL, p.OwnerID, p.Scope, p.End.UTC(), p.Days, p.ProjectID, p.Group, p.Order, p.Facet, p.Value, p.BeforeScore, p.BeforeTie, p.Limit).Scan(&raw, &scores, &ties)
	if err != nil {
		return PerformanceOverview{}, fmt.Errorf("read Run performance: %w", err)
	}
	var summary PerformanceOverview
	if err := strictjson.Decode(raw, &summary); err != nil {
		return PerformanceOverview{}, fmt.Errorf("decode Run performance: %w", err)
	}
	if len(scores) != len(summary.Items) || len(ties) != len(scores) {
		return PerformanceOverview{}, fmt.Errorf("inconsistent performance page")
	}
	for i := range summary.Items {
		summary.Items[i].Score = scores[i]
		summary.Items[i].Tie = ties[i]
	}
	return summary, nil
}
