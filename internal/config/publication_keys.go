package config

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/contracts"
	postgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// PublicationKeys binds normalized publication requests independently of the
// filesystem. Bind must commit before returning; a receipt is intent, not proof
// that the YAML has been published. Check never reserves an invalid request.
type PublicationKeys interface {
	Check(context.Context, string, string) error
	Bind(context.Context, string, string) error
}

type publicationKeys struct{ pool *pgxpool.Pool }

// NewPublicationKeys uses the common immutable receipt owner, without keeping
// a process-local dictionary or introducing a publication table.
func NewPublicationKeys(pool *pgxpool.Pool) PublicationKeys { return publicationKeys{pool} }

func publicationKeyError(err error) error {
	if errors.Is(err, postgres.ErrReceiptMismatch) {
		return contracts.ErrIdempotencyConflict
	}
	return err
}

func (s publicationKeys) Check(ctx context.Context, key, digest string) error {
	_, _, err := postgres.FindReceipt(ctx, s.pool, postgres.ConfigurationReceiptKey(key), digest)
	return publicationKeyError(err)
}

func (s publicationKeys) Bind(ctx context.Context, key, digest string) error {
	err := postgres.InTx(ctx, s.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		_, _, err := postgres.KeyedMutation(ctx, tx, postgres.ConfigurationReceiptKey(key), digest, func() (postgres.Receipt, error) {
			return postgres.Receipt{Operation: "configuration.publish", ResourceID: "managed-catalog", Response: []byte(`{}`)}, nil
		})
		return err
	})
	return publicationKeyError(err)
}
