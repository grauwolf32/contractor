package evalstore

import (
	"context"
	"encoding/json"
	"time"

	"github.com/grauwolf32/contractor/internal/evaldomain"
)

type LeaderboardParams struct {
	OwnerID, ExperimentID, Snapshot, AfterID string
	AfterCreatedAt                           *time.Time
	Limit                                    int
}

type LeaderboardIdentity struct {
	SeriesID     string `json:"seriesId"`
	ExperimentID string `json:"experimentId"`
	Name         string `json:"name"`
}

type LeaderboardSeries struct {
	LeaderboardIdentity
	ProjectID       string                 `json:"projectId"`
	Dataset         *evaldomain.DatasetRef `json:"dataset,omitempty"`
	ExperimentCount int                    `json:"experimentCount"`
	UpdatedAt       time.Time              `json:"updatedAt"`
}

type LeaderboardEntry struct {
	LeaderboardIdentity
	Snapshot string           `json:"viewSnapshot"`
	A        string           `json:"a"`
	B        string           `json:"b"`
	Total    EfficiencyTotals `json:"total"`
}

type LeaderboardPage struct {
	Series   []LeaderboardSeries
	Entries  []LeaderboardEntry
	Snapshot string
	HasMore  bool
	LastTime time.Time
	LastID   string
}

func (s *Store) Leaderboard(ctx context.Context, p LeaderboardParams) (LeaderboardPage, error) {
	var out LeaderboardPage
	if p.OwnerID == "" || p.Limit < 1 || p.Limit > evaldomain.MaxPageSize {
		return out, evaldomain.Failure("eval_invalid")
	}
	query := leaderboardSeriesSQL
	args := []any{p.OwnerID, p.AfterCreatedAt, p.AfterID, p.Limit}
	if p.ExperimentID != "" {
		query = leaderboardEntriesSQL
		args = append(args, p.ExperimentID)
		out.Entries = []LeaderboardEntry{}
	} else {
		out.Series = []LeaderboardSeries{}
	}
	rows, err := s.db.Query(ctx, query, args...)
	if err != nil {
		return out, err
	}
	defer rows.Close()
	for rows.Next() {
		// A single null page row still carries the fence, even after the
		// last remaining entry was deleted between requests.
		var key, id, name, project, snapshot *string
		var created, updated *time.Time
		var more *bool
		var count *int
		var dataset, variants, counts, stats []byte
		dest := []any{&out.Snapshot, &key, &id, &created, &more, &name}
		if p.ExperimentID == "" {
			dest = append(dest, &project, &count, &updated, &dataset)
		} else {
			dest = append(dest, &snapshot, &variants, &counts, &stats)
		}
		if err := rows.Scan(dest...); err != nil {
			return out, err
		}
		if p.Snapshot != "" && p.Snapshot != out.Snapshot {
			return out, evaldomain.Failure("eval_view_changed")
		}
		if id == nil {
			continue
		}
		identity := LeaderboardIdentity{SeriesID: *key, ExperimentID: *id, Name: *name}
		out.LastID, out.LastTime, out.HasMore = *id, created.UTC(), *more
		if p.ExperimentID == "" {
			series := LeaderboardSeries{LeaderboardIdentity: identity, ProjectID: *project, ExperimentCount: *count, UpdatedAt: updated.UTC()}
			if dataset != nil {
				if err := json.Unmarshal(dataset, &series.Dataset); err != nil {
					return out, err
				}
			}
			out.Series = append(out.Series, series)
			continue
		}
		if snapshot == nil {
			return out, evaldomain.Failure("eval_member_conflict")
		}
		entry := LeaderboardEntry{LeaderboardIdentity: identity, Snapshot: *snapshot}
		if err := entry.readTotals(variants, counts, stats); err != nil {
			return out, err
		}
		out.Entries = append(out.Entries, entry)
	}
	if err := rows.Err(); err != nil {
		return out, err
	}
	if out.Snapshot == "" {
		return out, evaldomain.Failure("eval_not_found")
	}
	return out, nil
}

func (e *LeaderboardEntry) readTotals(variants, counts, stats []byte) error {
	var arms []PublicVariant
	var summary map[string]evaldomain.Counts
	if err := json.Unmarshal(variants, &arms); err != nil {
		return err
	}
	if err := json.Unmarshal(counts, &summary); err != nil {
		return err
	}
	if err := json.Unmarshal(stats, &e.Total); err != nil {
		return err
	}
	for _, arm := range arms {
		if arm.ID == e.Total.A.VariantID {
			e.A = arm.Selector
		}
		if arm.ID == e.Total.B.VariantID {
			e.B = arm.Selector
		}
	}
	if e.A == "" || e.B == "" || !e.Total.Matches(summary) {
		return evaldomain.Failure("eval_member_conflict")
	}
	return nil
}

// Matches applies the same published count invariant on Efficiency and on
// every Leaderboard entry before exposing its costs or quality.
func (t EfficiencyTotals) Matches(summary map[string]evaldomain.Counts) bool {
	for _, arm := range []EfficiencyArm{t.A, t.B} {
		counts := summary[arm.VariantID]
		if t.Count == 0 || counts.Expected != t.Count || counts.EndToEndPassed != arm.Passed {
			return false
		}
	}
	return true
}
