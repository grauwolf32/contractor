package evalservice

import (
	"context"
	"slices"
	"time"

	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalstore"
)

type Efficiency struct {
	evalstore.EfficiencyPage
	Snapshot    string `json:"viewSnapshot"`
	Freshness   string `json:"freshness"`
	HasMore     bool   `json:"-"`
	LastOrdinal int    `json:"-"`
}

func (s *Service) Efficiency(ctx context.Context, p MemberPageParams) (Efficiency, error) {
	var out Efficiency
	if !validPage(p.AfterOrdinal, p.Limit) || !slices.Contains([]string{"", "all", "lost", "gain", "miss", "both", "gaps", "unresolved"}, p.Filter) {
		return out, evaldomain.Failure("eval_invalid")
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	err := s.withSelectedView(ctx, p, func(st *evalstore.Store, e evalstore.Experiment, v evalstore.View, _ preparedSetup) error {
		data, err := st.Efficiency(ctx, selectedPageParams(p, v))
		if err != nil {
			return err
		}
		if !data.Total.Matches(v.Summary.Counts) {
			return evaldomain.Failure("eval_member_conflict")
		}
		if len(data.Items) > p.Limit {
			out.HasMore = true
			data.Items = data.Items[:p.Limit]
			out.LastOrdinal = data.Items[p.Limit-1].Ordinal
		}
		out.EfficiencyPage = data
		out.Snapshot, out.Freshness = v.Snapshot, v.Freshness
		return nil
	})
	return out, err
}

func (s *Service) Leaderboard(ctx context.Context, p evalstore.LeaderboardParams) (evalstore.LeaderboardPage, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	return evalstore.NewPostgresStore(s.pool, s.storage).Leaderboard(ctx, p)
}
