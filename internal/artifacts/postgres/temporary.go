package postgres

import (
	"context"
	"errors"
	"log/slog"
	"time"

	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// TemporaryMaintenance belongs to ArtifactStore and is independent of
// Workflow admission. It probes the index immediately on Server startup.
type TemporaryMaintenance struct {
	storage *Storage
	pool    *pgxpool.Pool
	logger  *slog.Logger
}

func (s *Storage) TemporaryMaintenance(pool *pgxpool.Pool, logger *slog.Logger) *TemporaryMaintenance {
	return &TemporaryMaintenance{storage: s, pool: pool, logger: logger}
}

type temporaryCursor struct {
	closed               time.Time
	run, namespace, name string
}

func (m *TemporaryMaintenance) Run(ctx context.Context) error {
	var after temporaryCursor
	for ctx.Err() == nil {
		pass, cancel := pg.WithCleanupBudget(ctx)
		var next temporaryCursor
		err := pg.InTx(pass, m.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
			var err error
			next, _, err = m.storage.collectTemporary(pass, tx, after)
			return err
		})
		cancel()
		after = next
		delay := time.Second
		if err != nil && ctx.Err() == nil {
			m.logger.Warn("temporary artifact collection failed")
			delay = 5 * time.Second
		} else if after.closed.IsZero() {
			delay = 5 * time.Second
		}
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(delay):
		}
	}
	return nil
}

// One cleanup transaction owns a single page. Timeouts and unknown commits
// never authorize an unlink. collectUnreferencedVersions schedules exact
// filesystem generations through the transaction's AfterCommit callbacks.
func (s *Storage) collectTemporary(ctx context.Context, tx pgx.Tx, after temporaryCursor) (temporaryCursor, int, error) {
	rows, err := tx.Query(ctx, closedTemporarySQL, after.closed, after.run, after.namespace, after.name, MaxHistoryCandidatesPerTransaction)
	if err != nil {
		return temporaryCursor{}, 0, err
	}
	defer rows.Close()
	var ids, spaces, names, revisions, versions []string
	var bytes int64
	var next temporaryCursor

	for rows.Next() {
		var key temporaryCursor
		var revision, version string
		var size int64
		if err := rows.Scan(&key.closed, &key.run, &key.namespace, &key.name, &revision, &version, &size); err != nil {
			return next, 0, err
		}
		if len(ids) >= MaxHistoryRemovalsPerTransaction || len(ids) > 0 && bytes+size > MaxHistoryReclaimBytesPerPass {
			break
		}
		next = key
		if version == "" {
			continue
		}
		bytes += size
		ids = append(ids, key.run)
		spaces = append(spaces, key.namespace)
		names = append(names, key.name)
		revisions = append(revisions, revision)
		versions = append(versions, version)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return next, 0, err
	}
	if len(ids) == 0 {
		return next, 0, nil
	}
	if _, err := tx.Exec(ctx, `SELECT set_config($1,'evict',true)`, historyRetentionSetting); err != nil {
		return next, 0, err
	}
	for _, stmt := range []string{retireTemporarySQL, removeTemporarySQL} {
		tag, err := tx.Exec(ctx, stmt, ids, spaces, names, revisions)
		if err != nil {
			return next, 0, err
		}
		if tag.RowsAffected() != int64(len(ids)) {
			return next, 0, errors.New("temporary artifact set changed under lock")
		}
	}
	if err := s.collectUnreferencedVersions(ctx, tx, versions); err != nil {
		return next, 0, err
	}
	if _, err := tx.Exec(ctx, `SELECT set_config($1,'',true)`, historyRetentionSetting); err != nil {
		return next, 0, err
	}
	return next, len(ids), nil
}
