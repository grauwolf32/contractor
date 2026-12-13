package evalservice

import (
	"context"
	"github.com/grauwolf32/contractor/internal/evalstore"
)

func (s *Service) ExperimentCost(ctx context.Context, owner, id string) (evalstore.ExperimentCost, error) {
	return evalstore.NewPostgresStore(s.pool, s.storage).ExperimentCost(ctx, owner, id)
}
