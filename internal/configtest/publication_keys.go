package configtest

import (
	"context"
	"sync"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// PublicationKeys is test-only receipt storage for pure filesystem/HTTP tests.
// Real restart and transaction behavior must use PostgreSQL.
type PublicationKeys struct {
	mu     sync.Mutex
	values map[string]string
}

func (s *PublicationKeys) Check(ctx context.Context, key, digest string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.check(ctx, key, digest)
}
func (s *PublicationKeys) check(ctx context.Context, key, digest string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !contracts.ValidIdempotencyKey(key) || !contentdigest.Valid(digest) {
		return contracts.ErrValidation
	}
	if prior, ok := s.values[key]; ok && prior != digest {
		return contracts.ErrIdempotencyConflict
	}
	return nil
}
func (s *PublicationKeys) Bind(ctx context.Context, key, digest string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.check(ctx, key, digest); err != nil {
		return err
	}
	if s.values == nil {
		s.values = map[string]string{}
	}
	s.values[key] = digest
	return nil
}
