package postgres_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	. "github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/artifacts/blob/backends/filesystem"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	ap "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

const tempRun = "temporary-run"

func temporaryHold(ctx context.Context, db pg.DBTX, ref ArtifactRef, acquire, release bool) error {
	_, err := db.Exec(ctx, `WITH pin AS (SELECT jsonb_build_array(jsonb_build_array('run',$1::text,$2::text,$3::text,$4::text)) AS value)
 SELECT contractor_artifact_hold_apply(CASE WHEN $5 THEN value ELSE '[]' END,CASE WHEN $6 THEN value ELSE '[]' END,true) FROM pin`, tempRun, ref.Namespace, ref.Name, *ref.Revision, acquire, release)
	return err
}

func makeTemporary(t *testing.T, pool *pgxpool.Pool, storage *ap.Storage, name string) ArtifactRef {
	t.Helper()
	ctx := t.Context()
	var ref ArtifactRef
	err := pg.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		result, err := storage.TxRepository(tx).CreateTemporary(ctx, mustRunScope(t, tempRun), ArtifactRef{Namespace: artifactpolicy.CheckpointNamespace, Name: name}, Payload{MediaType: "text/plain", Data: []byte(name)})
		if err != nil {
			return err
		}
		ref = result.Ref
		return temporaryHold(ctx, tx, ref, true, false)
	})
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func temporaryPass(t *testing.T, pool *pgxpool.Pool, storage *ap.Storage, want int) {
	t.Helper()
	ctx := t.Context()
	if err := pg.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		n, err := ap.CollectTemporaryPage(ctx, storage, tx)
		if err == nil && n != want {
			return fmt.Errorf("removed %d, want %d", n, want)
		}
		return err
	}); err != nil {
		t.Fatal(err)
	}
}

func TestPostgresTemporaryArtifactLifetime(t *testing.T) {
	ctx := t.Context()
	pool := isolatedArtifactPool(t, ctx)
	createArtifactRun(t, ctx, pool, tempRun, true)
	s := artifactpgtest.NewStorage()
	repo := s.Repository(pool)
	scope := mustRunScope(t, tempRun)
	target := ArtifactRef{Namespace: artifactpolicy.CheckpointNamespace, Name: "shared"}
	content := Payload{MediaType: "text/plain", Data: []byte("shared")}
	create := func(ref ArtifactRef) error {
		return pg.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
			_, err := s.TxRepository(tx).CreateTemporary(ctx, scope, ref, content)
			return err
		})
	}
	if err := create(ArtifactRef{Namespace: "ordinary", Name: "shared"}); !errors.Is(err, ErrReservedNamespace) {
		t.Fatal("ordinary temporary", err)
	}
	if err := create(target); err == nil {
		t.Fatal("unheld temporary committed")
	}
	if _, err := repo.Metadata(ctx, scope, target); !errors.Is(err, ErrArtifactNotFound) {
		t.Fatal("unheld visible", err)
	}
	ref := makeTemporary(t, pool, s, "shared")
	// Same namespace and bytes, a different immutable policy.
	permanent, err := NewService(repo).CreateFrozen(ctx, scope, ArtifactRef{Namespace: target.Namespace, Name: "keep"}, content)
	if err != nil {
		t.Fatal(err)
	}
	hold := func(add, remove bool) {
		t.Helper()
		if err := temporaryHold(ctx, pool, ref, add, remove); err != nil {
			t.Fatal(err)
		}
	}
	inspect := func(count int, closed bool) {
		t.Helper()
		var n int
		var c bool
		if err := pool.QueryRow(ctx, `SELECT hold_count,closed_at IS NOT NULL FROM artifact_binding_revisions WHERE scope_id=$1 AND name=$2`, tempRun, ref.Name).Scan(&n, &c); err != nil || c != closed || n != count {
			t.Fatal("hold mismatch", n, c, err)
		}
	}
	hold(true, false)
	hold(true, true)
	inspect(2, false)
	hold(false, true)
	inspect(1, false)
	if _, err := repo.Read(ctx, scope, ref); err != nil {
		t.Fatal(err)
	}
	for _, sql := range []string{
		`UPDATE artifact_binding_revisions SET temporary=false WHERE name='shared'`,
		`UPDATE artifact_binding_revisions SET closed_at=clock_timestamp() WHERE name='shared'`,
		`DELETE FROM artifact_bindings WHERE name='shared'`,
		`DELETE FROM artifact_binding_revisions WHERE name='shared'`,
	} {
		if _, err := pool.Exec(ctx, sql); err == nil {
			t.Fatalf("guard accepted %s", sql)
		}
	}
	race, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = race.Rollback(context.Background()) }()
	if err := temporaryHold(ctx, race, ref, false, true); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Repository(race).Read(ctx, scope, ref); !errors.Is(err, ErrArtifactNotFound) {
		t.Fatal("closed read", err)
	}
	if err := race.Rollback(ctx); err != nil {
		t.Fatal(err)
	}
	inspect(1, false)
	// Acquire and release serialize on the same row. The committed winner
	// determines whether there is a second holder or a closed generation.
	result := make(chan error, 1)
	go func() { result <- temporaryHold(ctx, pool, ref, true, false) }()
	hold(false, true)
	if err := <-result; err == nil {
		inspect(1, false)
		hold(false, true)
	} else if !ap.IsExactRevisionMissing(err) {
		t.Fatal(err)
	}
	inspect(0, true)
	if err := temporaryHold(ctx, pool, ref, true, false); !ap.IsExactRevisionMissing(err) {
		t.Fatal("reacquired closed", err)
	}
	for _, r := range []ArtifactRef{ref, target} {
		if _, err := repo.Read(ctx, scope, r); !errors.Is(err, ErrArtifactNotFound) {
			t.Fatal("read after close", err)
		}
		if _, err := repo.Metadata(ctx, scope, r); !errors.Is(err, ErrArtifactNotFound) {
			t.Fatal("metadata after close", err)
		}
	}
	if _, err := NewService(repo).CreateFrozen(ctx, scope, target, content); err == nil {
		t.Fatal("replayed closed bytes")
	}
	if err := create(target); err == nil {
		t.Fatal("recreated closed target")
	}
	if _, err := pool.Exec(ctx, `DELETE FROM artifact_bindings WHERE name='shared'`); err == nil {
		t.Fatal("unguarded deletion")
	}
	temporaryPass(t, pool, s, 1)
	temporaryPass(t, pool, s, 0)
	if _, err := NewService(repo).CreateFrozen(ctx, scope, target, content); !errors.Is(err, ErrArtifactConflict) {
		t.Fatal("reused retired identity", err)
	}
	if err := create(target); !errors.Is(err, ErrArtifactConflict) {
		t.Fatal("reused retired temporary", err)
	}
	if got, err := repo.Read(ctx, scope, permanent.Ref); err != nil || string(got.Payload.Data) != "shared" {
		t.Fatal("lost shared content", err)
	}
	var lifetime int
	if err := pool.QueryRow(ctx, `SELECT revision_count FROM artifact_scopes WHERE scope_id=$1`, tempRun).Scan(&lifetime); err != nil || lifetime != 2 {
		t.Fatal("lifetime usage", lifetime, err)
	}
	purgeHistoryRun(t, ctx, pool, tempRun)
	if err := pool.QueryRow(ctx, `SELECT count(*) FROM artifact_retired_bindings`).Scan(&lifetime); err != nil || lifetime != 0 {
		t.Fatal("retained identity after purge", err)
	}
}

func TestPostgresTemporaryArtifactPages(t *testing.T) {
	ctx := t.Context()
	pool := isolatedArtifactPool(t, ctx)
	createArtifactRun(t, ctx, pool, tempRun, true)
	s := artifactpgtest.NewStorage()
	seedUnrelatedBindings(t, ctx, pool, 8000)
	live := makeTemporary(t, pool, s, "live")
	for i := range 137 {
		ref := makeTemporary(t, pool, s, fmt.Sprintf("page-%03d", i))
		if err := temporaryHold(ctx, pool, ref, false, true); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := pool.Exec(ctx, "VACUUM ANALYZE artifact_binding_revisions"); err != nil {
		t.Fatal(err)
	}
	rows, err := pool.Query(ctx, "EXPLAIN "+ap.ClosedTemporarySQL, time.Time{}, "", "", "", 64)
	if err != nil {
		t.Fatal(err)
	}
	var plan strings.Builder
	for rows.Next() {
		var line string
		if err := rows.Scan(&line); err != nil {
			t.Fatal(err)
		}
		plan.WriteString(line + "\n")
	}
	if err := rows.Err(); err != nil || !strings.Contains(plan.String(), "artifact_temporary_closed_idx") {
		t.Fatal("expiry index", err, plan.String())
	}
	for _, expected := range []int{64, 64, 9, 0} {
		temporaryPass(t, pool, s, expected)
	}
	if _, err := s.Repository(pool).Read(ctx, mustRunScope(t, tempRun), live); err != nil {
		t.Fatal(err)
	}
}

func TestPostgresTemporaryArtifactFilesystem(t *testing.T) {
	for _, fail := range []bool{false, true} {
		t.Run(fmt.Sprintf("unlink-error-%t", fail), func(t *testing.T) {
			ctx := t.Context()
			pool := isolatedArtifactPool(t, ctx)
			createArtifactRun(t, ctx, pool, tempRun, true)
			root := t.TempDir()
			files, err := filesystem.Open(ctx, root)
			if err != nil {
				t.Fatal(err)
			}
			defer files.Close()
			var backend blob.Storage = files
			if fail {
				backend = failedUnlinkStore{Storage: files}
			}
			s := artifactpgtest.NewConfigured(blob.NewRuntime(backend, nil), ap.DefaultHistoryPolicy())
			ref := makeTemporary(t, pool, s, "filesystem")
			if err := temporaryHold(ctx, pool, ref, false, true); err != nil {
				t.Fatal(err)
			}
			rollback := errors.New("rollback")
			if err := pg.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
				n, err := ap.CollectTemporaryPage(ctx, s, tx)
				if err != nil || n != 1 {
					return fmt.Errorf("rollback page %d: %v", n, err)
				}
				return rollback
			}); !errors.Is(err, rollback) {
				t.Fatal(err)
			}
			report, err := ap.CleanupFilesystemBlobs(ctx, pool, root, false)
			if err != nil || report.Referenced != 1 || report.Orphans != 0 {
				t.Fatal("early unlink", report, err)
			}
			temporaryPass(t, pool, s, 1)
			temporaryPass(t, pool, s, 0)
			report, err = ap.CleanupFilesystemBlobs(ctx, pool, root, true)
			if err != nil || report.Referenced != 0 || fail && report.Orphans != 1 || !fail && report.Orphans != 0 {
				t.Fatal("retired generation", report, err)
			}
		})
	}
}

// Share exact versions with an ordinary history. Each revision still charges
// its full size. The test only needs metadata, never 96 MiB of payload.
func TestPostgresTemporaryArtifactByteLimitAndPurge(t *testing.T) {
	ctx := t.Context()
	pool := isolatedArtifactPool(t, ctx)
	createArtifactRun(t, ctx, pool, tempRun, true)
	s := artifactpgtest.NewStorage()
	keep := historyBinding{"user", "user-1", "files", "large"}
	versions := seedLargeHistory(t, ctx, pool, keep, 3, 32<<20)
	for _, v := range versions {
		ref := ArtifactRef{Namespace: artifactpolicy.CheckpointNamespace, Name: v, Revision: &v}
		if err := pg.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
			if _, err := tx.Exec(ctx, `INSERT INTO artifact_scopes(scope_kind,scope_id) VALUES('run',$1) ON CONFLICT DO NOTHING`, tempRun); err != nil {
				return err
			}
			if _, err := tx.Exec(ctx, `INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,frozen,retained_revisions,retained_bytes)
     VALUES ('run',$1,$2,$3,$3,true,1,33554432)`, tempRun, ref.Namespace, v); err != nil {
				return err
			}
			if _, err := tx.Exec(ctx, `INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id,temporary)
     VALUES ('run',$1,$2,$3,$3,$3,true)`, tempRun, ref.Namespace, v); err != nil {
				return err
			}
			return temporaryHold(ctx, tx, ref, true, false)
		}); err != nil {
			t.Fatal(err)
		}
		if err := temporaryHold(ctx, pool, ref, false, true); err != nil {
			t.Fatal(err)
		}
	}
	temporaryPass(t, pool, s, 2)
	// Scope purge has priority. The pass skips the locked scope and cannot
	// remove a version which the neighboring history still references.
	tx, err := pg.BeginTx(ctx, pool, pgx.TxOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback(context.Background()) }()
	if _, err := tx.Exec(ctx, `SELECT 1 FROM artifact_scopes WHERE scope_kind='run' AND scope_id=$1 FOR UPDATE`, tempRun); err != nil {
		t.Fatal(err)
	}
	temporaryPass(t, pool, s, 0)
	purger, err := s.Purger(tx)
	if err != nil {
		t.Fatal(err)
	}
	if err := purger.PurgeRun(ctx, tempRun); err != nil {
		t.Fatal(err)
	}
	if err := tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	temporaryPass(t, pool, s, 0)
	if got := historyRevisions(t, ctx, pool, keep); len(got) != 3 {
		t.Fatal("lost shared history", got)
	}
	var count int
	if err := pool.QueryRow(ctx, `SELECT count(*) FROM artifact_versions WHERE version_id=ANY($1)`, versions).Scan(&count); err != nil || count != 3 {
		t.Fatal("lost shared versions", count, err)
	}
}
