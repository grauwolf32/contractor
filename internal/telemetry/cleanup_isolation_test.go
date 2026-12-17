package telemetry

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

func TestCleanupExpiredIsolatesTableFailures(t *testing.T) {
	for _, firstFailure := range []error{errors.New("metrics unavailable"), context.DeadlineExceeded} {
		t.Run(firstFailure.Error(), func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
			defer cancel()
			db := &cleanupIsolationDB{t: t, parent: ctx, failure: firstFailure}
			settled, err := NewRepository(db).CleanupExpired(ctx, time.Now(), 10)
			if settled != 4 || db.calls != 3 || !errors.Is(err, firstFailure) {
				t.Fatalf("settled = %d, calls = %d, error = %v", settled, db.calls, err)
			}
		})
	}
}

type cleanupIsolationDB struct {
	postgres.DBTX
	t       *testing.T
	parent  context.Context
	first   context.Context
	failure error
	calls   int
}

func (d *cleanupIsolationDB) QueryRow(ctx context.Context, _ string, _ ...any) pgx.Row {
	d.calls++
	childDeadline, ok := ctx.Deadline()
	parentDeadline, _ := d.parent.Deadline()
	if !ok || !childDeadline.Before(parentDeadline) {
		d.t.Fatal("stage metrics did not receive a deadline earlier than the pass deadline")
	}
	d.first = ctx
	return cleanupFailureRow{d.failure}
}

func (d *cleanupIsolationDB) Exec(ctx context.Context, sql string, _ ...any) (pgconn.CommandTag, error) {
	d.calls++
	table := "allocation_execution_reports"
	if d.calls == 3 {
		table = "planner_execution_reports"
	}
	if d.calls > 3 || !strings.Contains(sql, "DELETE FROM "+table) {
		d.t.Fatalf("unexpected statement on call %d", d.calls)
	}
	if ctx.Err() != nil || d.first.Err() == nil {
		d.t.Fatalf("report inherited metrics cancellation, or metrics context was not closed: %v, %v", ctx.Err(), d.first.Err())
	}
	return pgconn.NewCommandTag("DELETE 2"), nil
}

type cleanupFailureRow struct{ err error }

func (r cleanupFailureRow) Scan(...any) error { return r.err }
