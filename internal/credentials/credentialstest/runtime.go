// Package credentialstest builds encrypted Runtime credential services for
// cross-package tests. Callers own the migrated pool and all business rows.
package credentialstest

import (
	"bytes"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore/hookstore"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/persistence/leasetest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/jackc/pgx/v5/pgxpool"
)

// NewRuntimeService uses the real encrypted store and reference readers,
// including the dedicated lease connection needed by a one-connection pool.
func NewRuntimeService(t testing.TB, pool *pgxpool.Pool) (*credentials.RuntimeCredentialService, *credentials.LifecycleBarrier) {
	t.Helper()
	cipher, err := credentials.NewTokenCipher(bytes.Repeat([]byte{0x63}, 32))
	if err != nil {
		t.Fatal(err)
	}
	barrier := credentials.NewLifecycleBarrier()
	service, err := credentials.NewRuntimeCredentialService(credentials.RuntimeCredentialServiceOptions{
		Pool: pool, Lease: leasetest.Hold(t, pool).Lease, Cipher: cipher, Barrier: barrier,
		Usage: credentials.NewRuntimeCredentialRepository(pool), Projects: projectstore.NewPostgresStore(pool), Audits: hookstore.NewCredentialHolds(pool, artifactpgtest.NewStorage()),
	})
	if err != nil {
		t.Fatal(err)
	}
	return service, barrier
}
