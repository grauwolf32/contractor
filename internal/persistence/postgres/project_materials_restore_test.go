//go:build integration && backuprestore

package postgres_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/jackc/pgx/v5/pgxpool"
)

// This explicit rehearsal also needs PostgreSQL client tools and CREATEDB.
// Routine migration tests exercise the same fixture without these privileges.
func TestPostgresProjectMaterialsRestore(t *testing.T) {
	for _, backend := range []blob.Backend{blob.Postgres, blob.Filesystem} {
		t.Run(string(backend), func(t *testing.T) {
			ctx := t.Context()
			source := seedCutover(t, backend)
			source.verify(t, false)
			schema := source.pool.Config().ConnConfig.RuntimeParams["search_path"]
			if !strings.HasPrefix(schema, "contractor_test_") {
				t.Fatal("expected an isolated source schema")
			}
			dump := filepath.Join(t.TempDir(), "before.dump")
			cutoverTool(t, source.pool, "pg_dump", "--format=custom", "--no-owner", "--schema", schema, "--file", dump)
			backup := filepath.Join(t.TempDir(), "blobs")
			if backend == blob.Filesystem {
				if err := os.CopyFS(backup, os.DirFS(source.path)); err != nil {
					t.Fatal(err)
				}
			}
			// The backup predates the upgrade. A recovery exercise must find the
			// old versions, even after the working copy was successfully converted.
			source.upgrade(t)
			restored := source
			cfg, err := pgxpool.ParseConfig(postgrestest.NewDatabase(t, ctx, ""))
			if err != nil {
				t.Fatal("invalid recovery test database")
			}
			cfg.ConnConfig.RuntimeParams["search_path"] = schema
			restored.pool, err = pgxpool.NewWithConfig(ctx, cfg)
			if err != nil {
				t.Fatal("opening recovery test pool")
			}
			t.Cleanup(restored.pool.Close)
			cutoverTool(t, restored.pool, "pg_restore", "--exit-on-error", "--no-owner", "--dbname", cfg.ConnConfig.Database, dump)
			if backend == blob.Filesystem {
				restored.path = ""
				if _, err = restored.migrate(t); err == nil || !strings.Contains(err.Error(), "--artifact-blob-path") {
					t.Fatalf("database-only restore must detect the missing filesystem: %v", err)
				}
				destination, err := filepath.EvalSymlinks(t.TempDir())
				if err != nil {
					t.Fatal(err)
				}
				restored.path = filepath.Join(destination, "restored-blobs")
				if err = os.CopyFS(restored.path, os.DirFS(backup)); err != nil {
					t.Fatal(err)
				}
			}
			restored.storage = cutoverStorage(t, restored.path)
			restored.verify(t, false)
			restored.upgrade(t)
		})
	}
}

func cutoverTool(t *testing.T, pool *pgxpool.Pool, tool string, args ...string) {
	t.Helper()
	cfg := pool.Config().ConnConfig
	cmd := exec.CommandContext(t.Context(), tool, args...)
	cmd.Env = append(os.Environ(), "PGHOST="+cfg.Host, "PGPORT="+strconv.Itoa(int(cfg.Port)), "PGUSER="+cfg.User, "PGPASSWORD="+cfg.Password, "PGDATABASE="+cfg.Database)
	output, err := cmd.CombinedOutput()
	if err != nil {
		message := string(output)
		if cfg.Password != "" {
			message = strings.ReplaceAll(message, cfg.Password, "<redacted>")
		}
		t.Fatalf("%s failed: %v (%s)", tool, err, message)
	}
}
