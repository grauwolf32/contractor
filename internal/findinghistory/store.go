package findinghistory

import (
	"context"
	"encoding/json"
	"errors"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	postgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

func Append(ctx context.Context, tx pgx.Tx, project string, record Record, workflow []byte) error {
	if record.Artifact != nil || validateWorkflow(record.Launch, workflow) != nil {
		return blob.ErrIntegrity
	}
	return appendFact(ctx, tx, project, record, workflow, Result{})
}

func AppendResult(ctx context.Context, tx pgx.Tx, project, receipt, run string, result Result, priorBytes int64) error {
	if !result.valid(run, receipt) {
		return blob.ErrIntegrity
	}
	data, err := json.Marshal(result.Link.Artifact)
	if err != nil {
		return err
	}
	// Charge a conservative allowance for JSONB spacing in the exact descriptor.
	if priorBytes+int64(len(data)+len(result.Link.SourceProvenance)+len(result.Link.LogicalKey)+544) > auditcontract.MaximumDocumentBytes {
		return auditstore.ErrEvidenceBudgetExhausted
	}
	return appendFact(ctx, tx, project, Record{ReceiptID: receipt, RunID: run, Kind: result.Kind, Artifact: &result.Link.Artifact}, nil, result)
}

func appendFact(ctx context.Context, tx pgx.Tx, project string, r Record, workflow []byte, result Result) error {
	id, err := r.identity(project, result.Link.LogicalKey)
	if err != nil {
		return err
	}
	_, err = tx.Exec(ctx, insertSQL, project, r.ReceiptID, id, r.Kind, r.RunID, r.AuditID, r.Launch, workflow, r.Execution, r.Operations, r.Imported, r.Direct, r.Edit, r.Artifact, result.Link.LogicalKey, []byte(result.Link.SourceProvenance), result.SourceCount, result.SourceBytes)
	return err
}

func scanRecord(row pgx.Row, project string, extra ...any) (Record, string, error) {
	var r Record
	var key string
	var data []byte
	args := []any{&r.ID, &r.Kind, &r.ReceiptID, &r.RunID, &r.AuditID, &r.CreatedAt, &key, &data}
	if err := row.Scan(append(args, extra...)...); err != nil {
		return r, key, err
	}
	var target any
	switch r.Kind {
	case "validation", "retest", "source-discovery":
		target = &r.Launch
	case "execution":
		target = &r.Execution
	case "operations":
		target = &r.Operations
	case "analyst-edit":
		target = &r.Edit
	case "direct-verification":
		target = &r.Direct
	case "audit-import":
		target = &r.Imported
	case "evidence", "judgment":
		target = &r.Artifact
	default:
		return r, key, blob.ErrIntegrity
	}
	if strictjson.Decode(data, target) != nil {
		return r, key, blob.ErrIntegrity
	}
	id, err := r.identity(project, key)
	if err != nil || r.ID != id || r.CreatedAt.IsZero() {
		return r, key, blob.ErrIntegrity
	}
	return r, key, nil
}

func Get(ctx context.Context, db postgres.DBTX, project, receipt, id string) (Record, []byte, error) {
	var workflow []byte
	r, _, err := scanRecord(db.QueryRow(ctx, getSQL, project, receipt, id), project, &workflow)
	if err == nil {
		err = validateWorkflow(r.Launch, workflow)
	}
	return r, workflow, err
}

// Page returns a keyset window, including a final sentinel when the byte
// budget is reached before the row limit. The caller owns the signed cursor.
func Page(ctx context.Context, db postgres.DBTX, project, receipt, after string, limit int) ([]Record, bool, error) {
	rows, err := db.Query(ctx, pageSQL, project, receipt, after, limit)
	if err != nil {
		return nil, false, err
	}
	defer rows.Close()
	records := make([]Record, 0, limit)
	size := 0
	var exceeded bool
	for rows.Next() {
		r, _, err := scanRecord(rows, project, &exceeded)
		if err != nil {
			return nil, false, err
		}
		// json.Marshal escapes HTML-sensitive text. Account for these
		// extra wire bytes before accepting the next projected item.
		data, err := json.Marshal(r)
		if err != nil {
			return nil, false, err
		}
		size += len(data) + 1
		exceeded = exceeded || size > (1<<20)-4096
		if exceeded && len(records) == 0 {
			return nil, false, blob.ErrIntegrity
		}
		records = append(records, r)
		if exceeded {
			break
		}
	}
	return records, exceeded, rows.Err()
}

func scanResult(row pgx.Row, project string) (Result, string, int64, error) {
	var result Result
	var provenance []byte
	var bytes int64
	r, key, err := scanRecord(row, project, &provenance, &result.SourceCount, &result.SourceBytes, &bytes)
	if err != nil {
		return result, "", 0, err
	}
	if r.Artifact == nil {
		return result, "", 0, blob.ErrIntegrity
	}
	result.Kind = r.Kind
	result.Link = auditstore.ArtifactLink{Scope: artifacts.ScopeProject, LogicalKey: key, Artifact: *r.Artifact, SourceProvenance: provenance}
	if !result.valid(r.RunID, r.ReceiptID) {
		return result, "", 0, blob.ErrIntegrity
	}
	return result, r.RunID, bytes, nil
}

func Baseline(ctx context.Context, db postgres.DBTX, project, receipt string, ref contracts.ArtifactRef) (auditstore.ArtifactLink, string, error) {
	result, run, _, err := scanResult(db.QueryRow(ctx, baselineSQL, project, receipt, ref), project)
	return result.Link, run, err
}

func Lookup(ctx context.Context, db postgres.DBTX, project, receipt, run, key string) (auditstore.ArtifactLink, bool, error) {
	result, _, _, err := scanResult(db.QueryRow(ctx, resultKeySQL, project, receipt, run, key), project)
	if errors.Is(err, pgx.ErrNoRows) {
		return auditstore.ArtifactLink{}, false, nil
	}
	return result.Link, err == nil, err
}

func Results(ctx context.Context, db postgres.DBTX, project, receipt, run string) ([]Result, int64, error) {
	rows, err := db.Query(ctx, resultsSQL, project, receipt, run)
	if err != nil {
		return nil, 0, err
	}
	defer rows.Close()
	var results []Result
	var size int64
	for rows.Next() {
		r, _, n, err := scanResult(rows, project)
		if err != nil {
			return nil, 0, err
		}
		if n > auditcontract.MaximumDocumentBytes || len(results) >= 256 {
			return nil, 0, auditstore.ErrEvidenceBudgetExhausted
		}
		size = n
		results = append(results, r)
	}
	return results, size, rows.Err()
}

func Purge(ctx context.Context, tx pgx.Tx, project string) (bool, error) {
	budget := postgres.CleanupBudget{RowLimit: 128, ByteLimit: 1 << 20}
	return postgres.DeleteWithinBudget(ctx, tx, &budget, postgres.BoundedDelete{
		Table: "finding_source_history", Filter: "project_id = $5", Order: "receipt_id, history_id",
		RowBytes: "detail_bytes + coalesce(octet_length(workflow),0) + coalesce(octet_length(provenance),0) + 1024", Args: []any{project},
	})
}
