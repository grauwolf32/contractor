package postgres_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"

	. "github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/contracts"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

// countingDB counts the statements a repository sends and whether any of
// them reads blob payloads.
type countingDB struct {
	persistencepostgres.DBTX
	mu           sync.Mutex
	statements   int
	payloadReads int
}

func (c *countingDB) record(sql string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.statements++
	if strings.Contains(sql, "payload") {
		c.payloadReads++
	}
}

func (c *countingDB) reset() (int, int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	statements, payloadReads := c.statements, c.payloadReads
	c.statements, c.payloadReads = 0, 0
	return statements, payloadReads
}

func (c *countingDB) Exec(ctx context.Context, sql string, args ...any) (pgconn.CommandTag, error) {
	c.record(sql)
	return c.DBTX.Exec(ctx, sql, args...)
}

func (c *countingDB) Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error) {
	c.record(sql)
	return c.DBTX.Query(ctx, sql, args...)
}

func (c *countingDB) QueryRow(ctx context.Context, sql string, args ...any) pgx.Row {
	c.record(sql)
	return c.DBTX.QueryRow(ctx, sql, args...)
}

type countingRevisionTx struct {
	pgx.Tx
	statements int
}

func (tx *countingRevisionTx) Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error) {
	tx.statements++
	return tx.Tx.Query(ctx, sql, args...)
}

// DescribeExact returns the descriptors Metadata reports for every exact
// revision in request order, reads them in one payload-free statement per
// MaxExactReadBatchSize references, and keeps an invalid reference distinct
// from a missing one and from a storage failure.
func TestDescribeExactReadsBoundedMetadataBatchesWithoutPayloads(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	pool := isolatedArtifactPool(t, ctx)
	counter := &countingDB{DBTX: pool}
	service := NewService(artifactpgtest.NewStorage().Repository(counter))
	scope, _ := UserScope("describe-owner")
	store, err := service.Scoped(scope)
	if err != nil {
		t.Fatal(err)
	}
	const revisions = 3*MaxExactReadBatchSize + 5
	refs := make([]ArtifactRef, 0, revisions+1)
	want := make([]contracts.ExactArtifact, 0, revisions+1)
	logical := ArtifactRef{Namespace: "evidence", Name: "versions"}
	var previous *string
	for index := range revisions {
		written, err := store.Write(ctx, ArtifactRef{Namespace: "evidence", Name: fmt.Sprintf("item-%03d", index)},
			Payload{MediaType: "text/plain", Data: []byte(fmt.Sprintf("evidence %d", index))}, nil)
		if err != nil {
			t.Fatal(err)
		}
		refs = append(refs, written.Ref)
		if index < 2 {
			version, err := store.Write(ctx, logical,
				Payload{MediaType: "application/json", Data: []byte(fmt.Sprintf(`{"version":%d}`, index))}, previous)
			if err != nil {
				t.Fatal(err)
			}
			previous = version.Ref.Revision
			refs = append(refs, version.Ref)
		}
	}
	// A repeated reference is described at each position.
	refs = append(refs, refs[0])
	for _, ref := range refs {
		metadata, err := store.Metadata(ctx, ref)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, metadata.Exact())
	}

	counter.reset()
	described, err := store.DescribeExact(ctx, refs)
	if err != nil {
		t.Fatal(err)
	}
	statements, payloadReads := counter.reset()
	batches := (len(refs) + MaxExactReadBatchSize - 1) / MaxExactReadBatchSize
	if statements != batches || payloadReads != 0 {
		t.Fatalf("%d references used %d statements and %d payload reads, want %d and 0",
			len(refs), statements, payloadReads, batches)
	}
	if len(described) != len(want) {
		t.Fatalf("described %d references, want %d", len(described), len(want))
	}
	for index := range want {
		if want[index].Verify(described[index]) != nil || described[index].MediaType != want[index].MediaType ||
			described[index].SizeBytes != want[index].SizeBytes {
			t.Fatalf("descriptor %d = %+v, want %+v", index, described[index], want[index])
		}
	}

	missingRevision := "rev_missing"
	missing := ArtifactRef{Namespace: "evidence", Name: "item-000", Revision: &missingRevision}
	mixed := append(append([]ArtifactRef{}, refs[:MaxExactReadBatchSize+1]...), missing)
	if result, err := store.DescribeExact(ctx, mixed); result != nil || !errors.Is(err, ErrArtifactNotFound) {
		t.Fatalf("missing revision = (%v, %v), want ErrArtifactNotFound", result, err)
	}
	// Current and requested historical revisions can coexist with a missing
	// alias. Repetition and holes preserve their exact requested positions.
	lookup := append(append([]ArtifactRef{}, refs...), logical, missing, logical)
	counter.reset()
	bindings, err := store.ResolveBindings(ctx, lookup)
	if err != nil {
		t.Fatal(err)
	}
	if reads, payloads := counter.reset(); reads != (len(lookup)+MaxExactReadBatchSize-1)/MaxExactReadBatchSize || payloads != 0 {
		t.Fatalf("lookup statements %d payloads %d", reads, payloads)
	}
	for i, expected := range want {
		if expected.Verify(bindings[i]) != nil {
			t.Fatalf("binding %d differs from exact version", i)
		}
	}
	if bindings[len(refs)+1] != (contracts.ExactArtifact{}) || !bindings[len(refs)].Ref.SameExact(refs[3]) || !bindings[len(refs)+2].Ref.SameExact(refs[3]) {
		t.Fatal("current or missing positions lost")
	}
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	counted := &countingRevisionTx{Tx: tx}
	repo := artifactpgtest.NewStorage().TxRepository(counted)
	if n, err := repo.RequireRevisions(ctx, scope, refs); err != nil || n != len(refs) || counted.statements != batches {
		t.Fatalf("locked %d revisions in %d queries: %v", n, counted.statements, err)
	}
	if n, err := repo.RequireRevisions(ctx, scope, mixed); n != len(mixed)-1 || !errors.Is(err, ErrArtifactNotFound) {
		t.Fatalf("missing revision at %d: %v", n, err)
	}
	if _, err := repo.RequireRevisions(ctx, scope, []ArtifactRef{logical}); !errors.Is(err, ErrExactRevisionRequired) {
		t.Fatalf("current reference allowed as pin: %v", err)
	}
	// A competing transaction cannot delete or update a locked key.
	_, err = pool.Exec(ctx, `SELECT 1 FROM artifact_binding_revisions
WHERE scope_kind=$1 AND scope_id=$2 AND namespace=$3 AND name=$4 AND revision=$5
FOR UPDATE NOWAIT`, scope.Kind(), scope.ID(), refs[0].Namespace, refs[0].Name, *refs[0].Revision)
	if persistencepostgres.SQLState(err) != persistencepostgres.SQLStateLockNotAvailable {
		t.Fatalf("missing key-share lock: %v", err)
	}
	if err := tx.Rollback(ctx); err != nil {
		t.Fatal(err)
	}
	foreignScope, _ := UserScope("another-owner")
	foreign, err := service.Scoped(foreignScope)
	if err != nil {
		t.Fatal(err)
	}
	if result, err := foreign.DescribeExact(ctx, refs[:1]); result != nil || !errors.Is(err, ErrArtifactNotFound) {
		t.Fatalf("foreign-scope revision = (%v, %v), want ErrArtifactNotFound", result, err)
	}
	counter.reset()
	for name, invalid := range map[string]struct {
		ref  ArtifactRef
		want error
	}{
		"latest alias": {ArtifactRef{Namespace: "evidence", Name: "item-000"}, ErrExactRevisionRequired},
		"invalid name": {ArtifactRef{Namespace: "evidence", Name: "../escape", Revision: &missingRevision}, ErrInvalidName},
	} {
		request := append(append([]ArtifactRef{}, refs...), invalid.ref)
		if result, err := store.DescribeExact(ctx, request); result != nil || !errors.Is(err, invalid.want) {
			t.Fatalf("%s = (%v, %v), want %v", name, result, err, invalid.want)
		}
	}
	if statements, _ := counter.reset(); statements != 0 {
		t.Fatalf("invalid references sent %d statements, want none", statements)
	}
	if _, err := artifactpgtest.NewStorage().Repository(pool).DescribeExact(ctx, scope, make([]ArtifactRef, MaxExactReadBatchSize+1)); !errors.Is(err, blob.ErrTooLarge) {
		t.Fatalf("oversized repository batch = %v, want ErrPayloadTooLarge", err)
	}
	cancelled, cancelNow := context.WithCancel(ctx)
	cancelNow()
	_, err = store.DescribeExact(cancelled, refs)
	if err == nil || errors.Is(err, ErrArtifactNotFound) || errors.Is(err, ErrExactRevisionRequired) ||
		errors.Is(err, ErrInvalidName) {
		t.Fatalf("cancelled description = %v, want a storage failure", err)
	}
}
