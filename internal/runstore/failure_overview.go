package runstore

import (
	"context"
	"fmt"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type FailureQuery struct {
	OwnerID, ProjectID, Cause string
	Scope                     string
	Days, Limit               int
	AsOf                      time.Time
	Before                    *time.Time
	BeforeID                  string
}

type FailureSpend struct {
	Amount      *string `json:"amount"`
	Basis       string  `json:"basis"`
	Partial     int64   `json:"partial"`
	Unavailable int64   `json:"unavailable"`
}
type FailureConcentration struct {
	Name   string `json:"name"`
	Failed int64  `json:"failed"`
}
type FailureCause struct {
	TopProject *FailureConcentration `json:"topProject,omitempty"`
	Key        string                `json:"key"`
	Failed     int64                 `json:"failed"`
	Spend      FailureSpend          `json:"spend"`
}
type FailureDay struct {
	Day    string `json:"day"`
	Failed int64  `json:"failed"`
}
type FailureProject struct {
	ProjectID string `json:"projectId"`
	Name      string `json:"name"`
}
type FailedRun struct {
	RunID       string    `json:"runId"`
	Workflow    string    `json:"workflow"`
	ProjectName string    `json:"projectName"`
	FinishedAt  time.Time `json:"finishedAt"`
	Code        string    `json:"code"`
	Stage       string    `json:"stage"`
	Amount      *string   `json:"amount"`
	Basis       string    `json:"basis"`
	Coverage    string    `json:"coverage"`
}
type FailureOverview struct {
	Succeeded         int64            `json:"succeeded"`
	Failed            int64            `json:"failed"`
	Cancelled         int64            `json:"cancelled"`
	PreviousFailed    int64            `json:"previousFailed"`
	PreviousSucceeded int64            `json:"previousSucceeded"`
	ProjectCount      int64            `json:"projectCount"`
	AffectedProjects  int64            `json:"affectedProjects"`
	Spend             FailureSpend     `json:"spend"`
	ByScope           map[string]int64 `json:"byScope,omitempty"`
	Daily             []FailureDay     `json:"daily"`
	Causes            []FailureCause   `json:"causes"`
	Projects          []FailureProject `json:"projects"`
	MoreProjects      bool             `json:"moreProjects"`
	Items             []FailedRun      `json:"items"`
}

// RunFailures reads the chart, breakdown and one keyset page at one snapshot.
// Only the page includes attempt metadata. No logs, messages or model inputs.
func (s *PostgresStore) RunFailures(ctx context.Context, p FailureQuery) (FailureOverview, error) {
	if err := validateOpaque("ownerID", p.OwnerID); err != nil {
		return FailureOverview{}, err
	}
	if (p.Days != 7 && p.Days != 30) || p.AsOf.IsZero() || !pagelimit.ValidFetch(p.Limit) || (p.Before == nil) != (p.BeforeID == "") {
		return FailureOverview{}, invalidf("invalid failure window or page")
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var raw []byte
	err := s.db.QueryRow(ctx, failureOverviewSQL, p.OwnerID, p.Scope, p.AsOf.UTC(), p.Days, p.ProjectID, p.Cause, p.Before, p.BeforeID, p.Limit).Scan(&raw)
	if err != nil {
		return FailureOverview{}, fmt.Errorf("read Run failures: %w", err)
	}
	var summary FailureOverview
	if err := strictjson.Decode(raw, &summary); err != nil {
		return FailureOverview{}, fmt.Errorf("decode Run failures: %w", err)
	}
	return summary, nil
}
