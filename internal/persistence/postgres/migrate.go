package postgres

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io/fs"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/grauwolf32/contractor/internal/persistence/migrations"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

const migrationLockKey int64 = 0x436f6e7472616374
const migrationLockPoll = 250 * time.Millisecond

// migrationLockKeySQL derives the advisory key from the schema migrations
// write to. Migrators of one schema share one leader; isolated schemas in one
// database, such as concurrent test schemas, migrate independently.
const migrationLockKeySQL = `hashtextextended(current_schema(), $1)`

var (
	// ErrMigrationDrift means an already-recorded version no longer matches the
	// embedded migration name or checksum, or is unknown to this binary.
	ErrMigrationDrift = errors.New("PostgreSQL migration drift")
	// ErrMigrationsPending means the database has no migration ledger or is
	// missing one or more migrations embedded in this binary.
	ErrMigrationsPending = errors.New("PostgreSQL migrations pending; run contractor server migrate (or contractor-server migrate)")
	migrationName        = regexp.MustCompile(`^([0-9]{6})_([a-z0-9_]+)\.sql$`)
)

type MigrationResult struct {
	AppliedVersions []int64
	CurrentVersion  int64
}

type migration struct {
	version  int64
	name     string
	contents []byte
	checksum [sha256.Size]byte
}

// ApplyMigrations serializes migrators of the target schema with a
// transaction advisory lock, verifies recorded checksums, and applies every
// pending embedded migration under the operator-selected statement and lock
// timeouts of budgets; zero fields keep the defaults.
func ApplyMigrations(ctx context.Context, pool *pgxpool.Pool, budgets MigrationBudgets, prepare ...func(context.Context, pgx.Tx, string) error) (MigrationResult, error) {
	available, err := loadMigrations()
	if err != nil {
		return MigrationResult{}, err
	}
	return applyMigrations(ctx, pool, budgets, available, prepare...)
}

// applyMigrations applies the migrations of available that the ledger lacks
// in one transaction. Each migration file is one Exec call under the run
// deadline, while PostgreSQL applies the statement timeout to each statement
// of the file; every other call of the run is one statement under the client
// deadline of the statement timeout plus migrationQueryMargin (PER-R31).
func applyMigrations(ctx context.Context, pool *pgxpool.Pool, budgets MigrationBudgets, available []migration, prepare ...func(context.Context, pgx.Tx, string) error) (MigrationResult, error) {
	return runMigrations(ctx, pool, budgets, available, 0, nil, prepare...)
}

// ApplyOfflineMigrations fences the active Server for a deployment cutover.
// Even with an up-to-date ledger, validate and apply the replacement under
// the same schema lock, transaction and deadline as the schema changes.
func ApplyOfflineMigrations(ctx context.Context, pool *pgxpool.Pool, budgets MigrationBudgets, serverKey int64, finish func(context.Context, pgx.Tx) error, prepare ...func(context.Context, pgx.Tx, string) error) (MigrationResult, error) {
	available, err := loadMigrations()
	if err != nil {
		return MigrationResult{}, err
	}
	if finish == nil || serverKey == 0 {
		return MigrationResult{}, errors.New("missing offline migration boundary")
	}
	return runMigrations(ctx, pool, budgets, available, serverKey, finish, prepare...)
}

func runMigrations(ctx context.Context, pool *pgxpool.Pool, budgets MigrationBudgets, available []migration, serverKey int64, finish func(context.Context, pgx.Tx) error, prepare ...func(context.Context, pgx.Tx, string) error) (MigrationResult, error) {
	ctx, cancel, err := WithMigrationBudgets(ctx, budgets)
	if err != nil {
		return MigrationResult{}, err
	}
	defer cancel()
	fileCtx, err := withMigrationFileBudget(ctx)
	if err != nil {
		return MigrationResult{}, err
	}
	var result MigrationResult
	err = InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		if finish != nil {
			var exclusive bool
			if err := tx.QueryRow(ctx, "SELECT pg_try_advisory_xact_lock($1)", serverKey).Scan(&exclusive); err != nil {
				return err
			}
			if !exclusive {
				return errors.New("stop the active Server before offline migration")
			}
		}
		if err := waitForMigrationLock(ctx, tx); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `
CREATE TABLE IF NOT EXISTS contractor_schema_migrations (
    version bigint PRIMARY KEY CHECK (version > 0),
    name text NOT NULL CHECK (btrim(name) <> ''),
    checksum bytea NOT NULL CHECK (octet_length(checksum) = 32),
    applied_at timestamptz NOT NULL DEFAULT clock_timestamp()
)`); err != nil {
			return fmt.Errorf("create migration ledger: %w", err)
		}

		applied, err := readAppliedMigrations(ctx, tx)
		if err != nil {
			return err
		}
		state, err := compareMigrationLedger(available, applied)
		if err != nil {
			return err
		}
		result.CurrentVersion = state.currentVersion
		if _, err := tx.Exec(ctx, `SELECT set_config('contractor.fresh_install', $1, true), set_config('contractor.model_allocation', '', true)`, fmt.Sprint(len(applied) == 0)); err != nil {
			return fmt.Errorf("mark installation state: %w", err)
		}
		for _, item := range state.pending {
			// The composition root supplies any off-database inputs only for
			// pending files, under the same schema lock and transaction.
			for _, stage := range prepare {
				if err := stage(ctx, tx, item.name); err != nil {
					return fmt.Errorf("prepare migration %s: %w", item.name, err)
				}
			}
			if _, err := tx.Exec(fileCtx, string(item.contents)); err != nil {
				return fmt.Errorf("apply migration %s: %w", item.name, err)
			}
			if _, err := tx.Exec(ctx,
				`INSERT INTO contractor_schema_migrations (version, name, checksum) VALUES ($1, $2, $3)`,
				item.version, item.name, item.checksum[:],
			); err != nil {
				return fmt.Errorf("record migration %s: %w", item.name, err)
			}
			result.AppliedVersions = append(result.AppliedVersions, item.version)
			if item.version > result.CurrentVersion {
				result.CurrentVersion = item.version
			}
		}
		if finish != nil {
			return finish(ctx, tx)
		}
		return nil
	})
	if err != nil {
		return MigrationResult{}, err
	}
	return result, nil
}

// VerifyMigrations checks the committed ledger without changing the database.
// The migrator commits schema and ledger updates together, so one ledger read
// sees either the old complete version or the new complete version.
func VerifyMigrations(ctx context.Context, pool *pgxpool.Pool) error {
	available, err := loadMigrations()
	if err != nil {
		return err
	}
	applied, err := readAppliedMigrations(ctx, pool)
	if err != nil {
		if SQLState(err) == SQLStateUndefinedTable {
			return fmt.Errorf("%w: migration ledger contractor_schema_migrations is absent", ErrMigrationsPending)
		}
		return err
	}
	state, err := compareMigrationLedger(available, applied)
	if err != nil {
		return err
	}
	if len(state.pending) == 0 {
		return nil
	}
	versions := make([]string, len(state.pending))
	for index, item := range state.pending {
		versions[index] = fmt.Sprintf("%06d", item.version)
	}
	return fmt.Errorf("%w: missing embedded versions %s", ErrMigrationsPending, strings.Join(versions, ", "))
}

type migrationLedgerState struct {
	currentVersion int64
	pending        []migration
}

// Both the mutating migrator and read-only startup check compare the same
// embedded names and checksums before deciding whether any version is pending.
func compareMigrationLedger(available []migration, applied map[int64]appliedMigration) (migrationLedgerState, error) {
	state := migrationLedgerState{}
	availableVersions := make(map[int64]struct{}, len(available))
	for _, item := range available {
		availableVersions[item.version] = struct{}{}
	}
	for version := range applied {
		if _, exists := availableVersions[version]; !exists {
			return migrationLedgerState{}, fmt.Errorf("%w: database contains unknown version %06d", ErrMigrationDrift, version)
		}
	}
	for _, item := range available {
		if existing, exists := applied[item.version]; exists {
			if existing.name != item.name || existing.checksum != item.checksum {
				return migrationLedgerState{}, fmt.Errorf("%w: version %06d differs from embedded %s", ErrMigrationDrift, item.version, item.name)
			}
			state.currentVersion = item.version
			continue
		}
		state.pending = append(state.pending, item)
	}
	return state, nil
}

// A blocking advisory-lock call would inherit the much shorter DDL
// lock_timeout and statement_timeout. Polling keeps those transaction-local
// settings in force for migrations while the outer migrator context bounds
// the leader wait. Each poll also keeps the transaction from going idle.
func waitForMigrationLock(ctx context.Context, tx pgx.Tx) error {
	ticker := time.NewTicker(migrationLockPoll)
	defer ticker.Stop()
	for {
		var schema *string
		var acquired bool
		if err := tx.QueryRow(ctx, `
SELECT current_schema(), coalesce(pg_try_advisory_xact_lock(`+migrationLockKeySQL+`), false)`,
			migrationLockKey).Scan(&schema, &acquired); err != nil {
			return fmt.Errorf("lock PostgreSQL migrations: %w", err)
		}
		if schema == nil {
			return errors.New("lock PostgreSQL migrations: search_path names no existing schema")
		}
		if acquired {
			return nil
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("wait for PostgreSQL migration leader: %w", ctx.Err())
		case <-ticker.C:
		}
	}
}

type appliedMigration struct {
	name     string
	checksum [sha256.Size]byte
}

type migrationRowsQuerier interface {
	Query(context.Context, string, ...any) (pgx.Rows, error)
}

func readAppliedMigrations(ctx context.Context, querier migrationRowsQuerier) (map[int64]appliedMigration, error) {
	rows, err := querier.Query(ctx, `SELECT version, name, checksum FROM contractor_schema_migrations ORDER BY version`)
	if err != nil {
		return nil, fmt.Errorf("read applied migrations: %w", err)
	}
	defer rows.Close()
	result := make(map[int64]appliedMigration)
	for rows.Next() {
		var version int64
		var name string
		var rawChecksum []byte
		if err := rows.Scan(&version, &name, &rawChecksum); err != nil {
			return nil, fmt.Errorf("scan applied migration: %w", err)
		}
		if len(rawChecksum) != sha256.Size {
			return nil, fmt.Errorf("%w: version %06d has invalid checksum length", ErrMigrationDrift, version)
		}
		var checksum [sha256.Size]byte
		copy(checksum[:], rawChecksum)
		result[version] = appliedMigration{name: name, checksum: checksum}
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate applied migrations: %w", err)
	}
	return result, nil
}

func loadMigrations() ([]migration, error) {
	entries, err := fs.ReadDir(migrations.Files, ".")
	if err != nil {
		return nil, fmt.Errorf("list embedded migrations: %w", err)
	}
	result := make([]migration, 0, len(entries))
	seen := make(map[int64]string)
	for _, entry := range entries {
		if entry.IsDir() || entry.Name() == "embed.go" {
			continue
		}
		match := migrationName.FindStringSubmatch(entry.Name())
		if match == nil {
			return nil, fmt.Errorf("embedded migration has invalid name %q", entry.Name())
		}
		version, err := strconv.ParseInt(match[1], 10, 64)
		if err != nil || version <= 0 {
			return nil, fmt.Errorf("embedded migration has invalid version %q", entry.Name())
		}
		if previous, duplicate := seen[version]; duplicate {
			return nil, fmt.Errorf("embedded migrations %q and %q share version %06d", previous, entry.Name(), version)
		}
		seen[version] = entry.Name()
		contents, err := migrations.Files.ReadFile(entry.Name())
		if err != nil {
			return nil, fmt.Errorf("read embedded migration %q: %w", entry.Name(), err)
		}
		result = append(result, migration{
			version: version, name: entry.Name(), contents: contents, checksum: sha256.Sum256(contents),
		})
	}
	sort.Slice(result, func(i, j int) bool { return result[i].version < result[j].version })
	if len(result) == 0 {
		return nil, errors.New("no embedded PostgreSQL migrations")
	}
	return result, nil
}
