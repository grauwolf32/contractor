package pgstore

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/jackc/pgx/v5"
)

func reportOwnerCommand(ctx context.Context, tx pgx.Tx, f reportFixture, deletion bool) error {
	owner := NewOwnerStore(tx, artifactpgtest.NewStorage())
	if deletion {
		_, _, err := owner.RequestDelete(ctx, auditstore.DeleteParams{OwnerID: f.audit.OwnerID, AuditID: f.audit.AuditID, ExpectedRevision: f.audit.Revision, IdempotencyKey: "delete-report", RequestDigest: contentdigest.Bytes([]byte("delete-report"))})
		return err
	}
	_, _, err := owner.Transition(ctx, auditstore.TransitionParams{OwnerID: f.audit.OwnerID, AuditID: f.audit.AuditID, ExpectedRevision: f.audit.Revision, ExpectedState: auditstore.AuditFinalizing, TargetState: auditstore.AuditCancelling, IdempotencyKey: "cancel-report", RequestDigest: contentdigest.Bytes([]byte("cancel-report"))})
	return err
}

func TestSharedPostgresAuditReportPublicationOwnerRace(t *testing.T) {
	for _, deletion := range []bool{false, true} {
		for _, publisherFirst := range []bool{false, true} {
			for _, commit := range []bool{false, true} {
				t.Run(fmt.Sprintf("delete=%v/publisherFirst=%v/commit=%v", deletion, publisherFirst, commit), func(t *testing.T) {
					f := newReportFixture(t, 1)
					f.prepared(t)
					ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
					defer cancel()
					holder, err := f.pool.Begin(ctx)
					if err != nil {
						t.Fatal(err)
					}
					defer func() { _ = holder.Rollback(context.Background()) }()
					waiter, err := f.pool.Begin(ctx)
					if err != nil {
						t.Fatal(err)
					}
					defer func() { _ = waiter.Rollback(context.Background()) }()
					publish := func(tx pgx.Tx) error {
						_, _, err := NewClaimStore(tx, artifactpgtest.NewStorage()).finalizeReportStep(ctx, f.claim, f.audit.Revision)
						return err
					}
					owner := func(tx pgx.Tx) error { return reportOwnerCommand(ctx, tx, f, deletion) }
					first, second := owner, publish
					if publisherFirst {
						first, second = publish, owner
					}
					if err := first(holder); err != nil {
						t.Fatal(err)
					}
					done := make(chan error, 1)
					go func() {
						err := second(waiter)
						if err == nil {
							err = waiter.Commit(ctx)
						} else {
							_ = waiter.Rollback(context.Background())
						}
						done <- err
					}()
					waitForPostgresLock(t, ctx, f.pool, int(waiter.Conn().PgConn().PID()), done)
					if f.linkCount(t) != 0 || mustReportAudit(t, f.commonTaskFixture).State != auditstore.AuditFinalizing {
						t.Fatal("uncommitted state escaped")
					}
					if commit {
						err = holder.Commit(ctx)
					} else {
						err = holder.Rollback(ctx)
					}
					if err != nil {
						t.Fatal(err)
					}
					err = <-done
					if commit && !errors.Is(err, auditstore.ErrPrecondition) {
						t.Fatalf("loser crossed revision/state fence: %v", err)
					}
					if !commit && err != nil {
						t.Fatalf("rollback did not release winner: %v", err)
					}
					published := publisherFirst == commit
					audit := mustReportAudit(t, f.commonTaskFixture)
					if published {
						if audit.State != auditstore.AuditCompleted || f.linkCount(t) != 2 {
							t.Fatal("publication winner is incomplete")
						}
					} else if audit.State != auditstore.AuditCancelling || f.linkCount(t) != 0 || (audit.DeletionRequestedAt != nil) != deletion {
						t.Fatal("owner winner allowed publication or lost deletion intent")
					}
				})
			}
		}
	}
}

func TestSharedPostgresAuditReportMidPairFailureRollsBackCallerTransaction(t *testing.T) {
	for _, expiry := range []bool{false, true} {
		t.Run(fmt.Sprintf("claimExpiry=%v", expiry), func(t *testing.T) {
			f := newReportFixture(t, 1)
			f.prepared(t)
			body := `BEGIN IF NEW.logical_key='report/summary' THEN RAISE EXCEPTION 'injected second link failure'; END IF; RETURN NEW; END;`
			if expiry {
				body = `BEGIN UPDATE audit_controller_claims SET claimed_at=clock_timestamp()-interval '2 seconds', expires_at=clock_timestamp()-interval '1 second' WHERE audit_id=NEW.audit_id; RETURN NEW; END;`
			}
			if _, err := f.pool.Exec(t.Context(), `CREATE FUNCTION report_injected_fault() RETURNS trigger LANGUAGE plpgsql AS $$`+body+`$$`); err != nil {
				t.Fatal(err)
			}
			if _, err := f.pool.Exec(t.Context(), `CREATE TRIGGER report_injected_fault AFTER INSERT ON audit_artifact_links FOR EACH ROW EXECUTE FUNCTION report_injected_fault()`); err != nil {
				t.Fatal(err)
			}
			tx, err := f.pool.Begin(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = tx.Rollback(context.Background()) }()
			_, _, err = NewClaimStore(tx, artifactpgtest.NewStorage()).finalizeReportStep(t.Context(), f.claim, f.audit.Revision)
			if err == nil || expiry && !errors.Is(err, auditstore.ErrClaimLost) {
				t.Fatalf("injected fault not exercised: %v", err)
			}
			// Commit the caller after the rejected method: its internal savepoint must
			// already have undone the first Artifact/link, event and completion.
			if err := tx.Commit(t.Context()); err != nil {
				t.Fatal(err)
			}
			if f.linkCount(t) != 0 || mustReportAudit(t, f.commonTaskFixture).State != auditstore.AuditFinalizing {
				t.Fatal("partial report survived rejected publication")
			}
			if _, err := f.pool.Exec(t.Context(), `DROP TRIGGER report_injected_fault ON audit_artifact_links`); err != nil {
				t.Fatal(err)
			}
			if _, err := f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil {
				t.Fatal(err)
			}
			if f.linkCount(t) != 2 {
				t.Fatal("retry did not publish exact pair")
			}
		})
	}
}
