package postgres

import (
	"context"
	"fmt"
	"strings"

	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/artifacts/blob/backends/filesystem"
	"github.com/jackc/pgx/v5"
)

// StageMigrationBlobs supplies verified filesystem bytes to the SQL file
// about to run. The same transaction owns staging, conversion and ledger.
func StageMigrationBlobs(path string) func(context.Context, pgx.Tx, string) error {
	return func(ctx context.Context, tx pgx.Tx, name string) error {
		var query string
		switch {
		case strings.HasSuffix(name, "_finding_history.sql"):
			query = migrationFindingHistorySQL
		case strings.HasSuffix(name, "_audit_report_pages.sql"):
			query = migrationReportPagesSQL
		case strings.HasSuffix(name, "_audit_documents.sql"):
			query = migrationAuditDocumentsSQL
		default:
			return nil
		}
		if _, err := tx.Exec(ctx, `CREATE TEMP TABLE IF NOT EXISTS contractor_migration_blobs (
   sha256 bytea PRIMARY KEY, payload bytea NOT NULL CHECK(sha256=sha256(payload))
  ) ON COMMIT DROP`); err != nil {
			return err
		}
		var store *filesystem.Store
		after := []byte{}
		for {
			rows, err := tx.Query(ctx, query, after)
			if err != nil {
				return err
			}
			objects, err := pgx.CollectRows(rows, func(row pgx.CollectableRow) (blob.Object, error) {
				object := blob.Object{Backend: blob.Filesystem}
				err := row.Scan(&object.Digest, &object.Key, &object.Size)
				return object, err
			})
			if err != nil || len(objects) == 0 {
				return err
			}
			if store == nil {
				if path == "" {
					return fmt.Errorf("filesystem blob %x requires --artifact-blob-path", objects[0].Digest)
				}
				store, err = filesystem.OpenExisting(ctx, path)
				if err != nil {
					return err
				}
				defer store.Close()
			}
			for _, object := range objects {
				data, err := store.Read(ctx, object)
				if err != nil {
					return fmt.Errorf("read filesystem blob %x: %w", object.Digest, err)
				}
				if _, err = tx.Exec(ctx, `INSERT INTO pg_temp.contractor_migration_blobs(sha256,payload) VALUES ($1,$2) ON CONFLICT DO NOTHING`, object.Digest, data); err != nil {
					return err
				}
				after = object.Digest
			}
		}
	}
}
