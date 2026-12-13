package evalservice

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditservice"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/auditstoretest"
	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalstore"
	"github.com/grauwolf32/contractor/internal/findingintake"
)

// Hold an ordinary service call before its effect or after its committed reply.
// The database and both Audit entry points remain real. Channel observations,
// rather than an elapsed-time window, place cancellation/claim handover.
type submissionPilotAudits struct {
	AuditExecutor
	kind    string
	after   bool
	entered chan struct{}
	release chan struct{}
	once    sync.Once
	creates []auditservice.CreateDraftParams
	starts  []auditservice.StartParams
	created int
}

func (a *submissionPilotAudits) hold(ctx context.Context, kind string, after bool) error {
	var err error
	if a.kind == kind && a.after == after {
		a.once.Do(func() {
			close(a.entered)
			select {
			case <-a.release:
			case <-ctx.Done():
				err = ctx.Err()
			}
		})
	}
	return err
}

func (a *submissionPilotAudits) CreateDraft(ctx context.Context, p auditservice.CreateDraftParams) (auditstore.Audit, bool, error) {
	a.creates = append(a.creates, p)
	if err := a.hold(ctx, "audit-create", false); err != nil {
		return auditstore.Audit{}, false, err
	}
	v, created, err := a.AuditExecutor.CreateDraft(ctx, p)
	if created {
		a.created++
	}
	if err == nil {
		err = a.hold(ctx, "audit-create", true)
	}
	return v, created, err
}

func (a *submissionPilotAudits) Start(ctx context.Context, p auditservice.StartParams) (auditservice.StartedAudit, error) {
	a.starts = append(a.starts, p)
	if err := a.hold(ctx, "audit-start", false); err != nil {
		return auditservice.StartedAudit{}, err
	}
	v, err := a.AuditExecutor.Start(ctx, p)
	if err == nil {
		err = a.hold(ctx, "audit-start", true)
	}
	return v, err
}

func submissionPilotFixture(t *testing.T) (*serviceHarness, evalstore.Experiment, evalstore.Member, evalstore.Claim) {
	t.Helper()
	h := newHarness(t)
	e := h.preparedWithCapacity(t, "audit", 1)
	h.command(t, e, "start")
	tick(t, h.coordinator(t, "pilot-admission"))
	e = h.get(t, e.ID)
	if e.Outstanding != 1 || count(t, h.pool, "audits") != 0 {
		t.Fatal("expected one admitted member before any Audit effect")
	}
	store := evalstore.NewPostgresStore(h.pool, artifactpgtest.NewStorage())
	claims, err := store.Claim(t.Context(), "pilot-old", time.Minute, 1)
	if err != nil || len(claims) != 1 {
		t.Fatalf("claim: %+v %v", claims, err)
	}
	ids, err := store.ReconciliationCandidates(t.Context(), e.OwnerID, e.ID, 2)
	if err != nil || len(ids) != 1 {
		t.Fatalf("admitted members: %+v %v", ids, err)
	}
	m, err := store.Member(t.Context(), e.OwnerID, e.ID, ids[0])
	if err != nil {
		t.Fatal(err)
	}
	return h, e, m, claims[0]
}

func runSubmissionPilot(t *testing.T, h *serviceHarness, e evalstore.Experiment, m evalstore.Member, c evalstore.Claim, kind string, after bool) (*submissionPilotAudits, <-chan error, func()) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
	a := &submissionPilotAudits{AuditExecutor: h.audit.AuditExecutor, kind: kind, after: after, entered: make(chan struct{}), release: make(chan struct{})}
	h.driver.Audits = a
	done := make(chan error, 1)
	go func() { done <- h.driver.Reconcile(ctx, e, m, c) }()
	var once sync.Once
	release := func() { once.Do(func() { close(a.release) }) }
	t.Cleanup(func() { cancel(); release() })
	select {
	case <-a.entered:
	case err := <-done:
		t.Fatalf("reconciliation ended before held %s: %v", kind, err)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	return a, done, release
}

func submissionPilotResult(t *testing.T, done <-chan error) error {
	t.Helper()
	select {
	case err := <-done:
		return err
	case <-t.Context().Done():
		t.Fatal(t.Context().Err())
		return nil
	}
}

func submissionPilotState(t *testing.T, h *serviceHarness, e evalstore.Experiment, m evalstore.Member, kind string, want evalstore.SubmissionState, operation string) []byte {
	t.Helper()
	s := evalstore.NewPostgresStore(h.pool, artifactpgtest.NewStorage())
	sub, err := s.Submission(t.Context(), e.OwnerID, e.ID, m.MemberID)
	if err != nil || sub.State != want || (sub.ExecutionID != nil) != (want == evalstore.SubmissionAccepted) {
		t.Fatalf("submission: %+v %v; want %s", sub, err, want)
	}
	op, err := s.Suboperation(t.Context(), e.OwnerID, e.ID, m.MemberID, kind)
	if err != nil || op.State != operation || h.get(t, e.ID).Outstanding != 1 {
		t.Fatalf("operation: %+v %v; want %s with outstanding=1", op, err, operation)
	}
	return op.Request
}

func assertSubmissionPilotReplay(t *testing.T, h *serviceHarness, a *submissionPilotAudits) {
	t.Helper()
	if a.created != 1 || count(t, h.pool, "audits") != 1 || len(a.creates) < 2 {
		t.Fatalf("Audit replay: created=%d calls=%d", a.created, len(a.creates))
	}
	for _, p := range a.creates[1:] {
		first := a.creates[0]
		if p.IdempotencyKey != first.IdempotencyKey || p.RequestDigest != first.RequestDigest || p.AuditID != first.AuditID || p.ProjectID != first.ProjectID {
			t.Fatal("Audit creation replay changed identity")
		}
	}
	for _, p := range a.starts[1:] {
		first := a.starts[0]
		if p.IdempotencyKey != first.IdempotencyKey || p.RequestDigest != first.RequestDigest || p.AuditID != first.AuditID || p.ExpectedRevision != first.ExpectedRevision {
			t.Fatal("Audit start replay changed identity")
		}
	}
}

func TestSharedPostgresEvalSubmissionPilotClaimHandover(t *testing.T) {
	for _, kind := range []string{"audit-create", "audit-start"} {
		for _, after := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/committed=%t", kind, after), func(t *testing.T) {
				h, e, m, old := submissionPilotFixture(t)
				a, done, release := runSubmissionPilot(t, h, e, m, old, kind, after)
				request := submissionPilotState(t, h, e, m, kind, evalstore.SubmissionIntent, "intent")
				if _, err := h.pool.Exec(t.Context(), `UPDATE eval_controller_claims SET expires_at=clock_timestamp() WHERE experiment_id=$1`, e.ID); err != nil {
					t.Fatal(err)
				}
				store := evalstore.NewPostgresStore(h.pool, artifactpgtest.NewStorage())
				claims, err := store.Claim(t.Context(), "pilot-new", time.Minute, 1)
				if err != nil || len(claims) != 1 || claims[0].Epoch <= old.Epoch {
					t.Fatalf("replacement claim: %+v %v", claims, err)
				}
				release()
				if err := submissionPilotResult(t, done); !errors.Is(err, evalstore.ErrClaimLost) {
					t.Fatalf("late acknowledgement: %v; want lost claim", err)
				}
				submissionPilotState(t, h, e, m, kind, evalstore.SubmissionIntent, "intent")
				if err := h.driver.Reconcile(t.Context(), h.get(t, e.ID), m, claims[0]); err != nil {
					t.Fatal(err)
				}
				if got := submissionPilotState(t, h, e, m, kind, evalstore.SubmissionAccepted, "succeeded"); !bytes.Equal(got, request) {
					t.Fatal("handover changed the retained operation request")
				}
				assertSubmissionPilotReplay(t, h, a)
				if err := store.ReleaseClaim(t.Context(), old); !errors.Is(err, evalstore.ErrClaimLost) {
					t.Fatalf("stale release: %v", err)
				}
			})
		}
	}
}

func TestSharedPostgresEvalSubmissionPilotCancellationBetweenSteps(t *testing.T) {
	for _, startIntent := range []bool{false, true} {
		t.Run(fmt.Sprintf("startIntent=%t", startIntent), func(t *testing.T) {
			h, e, m, claim := submissionPilotFixture(t)
			kind, after := "audit-create", true
			if startIntent {
				kind, after = "audit-start", false
			}
			_, done, release := runSubmissionPilot(t, h, e, m, claim, kind, after)
			h.command(t, h.get(t, e.ID), "cancel")
			release()
			err := submissionPilotResult(t, done)
			var starts int
			if queryErr := h.pool.QueryRow(t.Context(), `SELECT count(*) FROM eval_suboperations WHERE kind='audit-start'`).Scan(&starts); queryErr != nil {
				t.Fatal(queryErr)
			}
			if !startIntent && starts != 0 {
				t.Fatal("new start intent after cancellation")
			}
			if !startIntent && !evaldomain.IsCode(err, "eval_project_deleting") || startIntent && err != nil {
				t.Fatalf("cancellation boundary: %v", err)
			}
			if h.get(t, e.ID).Outstanding != 1 {
				t.Fatal("uncertain or active Audit released its outstanding slot")
			}
			if err := h.driver.Reconcile(t.Context(), h.get(t, e.ID), m, claim); err != nil {
				t.Fatal(err)
			}
			if startIntent {
				h.finishAudits(t)
			} else {
				store := auditstoretest.NewStore(h.pool, artifactpgtest.NewStorage()).WithPurgeDependencies(findingintake.DeleteAuditHoldsBatch)
				claims, err := store.Claim(t.Context(), auditstore.ClaimParams{HolderID: "pilot-purge", Lease: time.Minute, Limit: 1})
				if err != nil || len(claims) != 1 {
					t.Fatalf("draft deletion claim: %+v %v", claims, err)
				}
				if err := store.PurgeClaimed(t.Context(), claims[0], auditdomain.ArtifactNamespace(claims[0].AuditID)); err != nil {
					t.Fatal(err)
				}
			}
			for range 2 {
				if err := h.driver.Reconcile(t.Context(), h.get(t, e.ID), m, claim); err != nil {
					t.Fatal(err)
				}
			}
			sub, err := evalstore.NewPostgresStore(h.pool, artifactpgtest.NewStorage()).Submission(t.Context(), e.OwnerID, e.ID, m.MemberID)
			want := evalstore.SubmissionRejected
			if startIntent {
				want = evalstore.SubmissionTerminal
			}
			if err != nil || sub.State != want || h.get(t, e.ID).Outstanding != 0 || (sub.ExecutionID != nil) != startIntent {
				t.Fatalf("settled submission: %+v %v, want %s once", sub, err, want)
			}
			if !startIntent && count(t, h.pool, "audits") != 0 {
				t.Fatal("never-started Audit resurrected")
			}
		})
	}
}

func TestSharedPostgresEvalSubmissionPilotAcknowledgementRollback(t *testing.T) {
	for _, atCommit := range []bool{false, true} {
		t.Run(fmt.Sprintf("atCommit=%t", atCommit), func(t *testing.T) {
			h, e, m, claim := submissionPilotFixture(t)
			a, done, release := runSubmissionPilot(t, h, e, m, claim, "audit-start", true)
			request := submissionPilotState(t, h, e, m, "audit-start", evalstore.SubmissionIntent, "intent")
			if _, err := h.pool.Exec(t.Context(), `CREATE FUNCTION pilot_reject_ack() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'pilot acknowledgement rollback'; END $$`); err != nil {
				t.Fatal(err)
			}
			trigger := `CREATE TRIGGER pilot_ack BEFORE UPDATE ON eval_suboperations FOR EACH ROW WHEN (NEW.kind='audit-start' AND NEW.state='succeeded') EXECUTE FUNCTION pilot_reject_ack()`
			if atCommit {
				trigger = `CREATE CONSTRAINT TRIGGER pilot_ack AFTER UPDATE ON eval_suboperations DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.kind='audit-start' AND NEW.state='succeeded') EXECUTE FUNCTION pilot_reject_ack()`
			}
			if _, err := h.pool.Exec(t.Context(), trigger); err != nil {
				t.Fatal(err)
			}
			release()
			if err := submissionPilotResult(t, done); err == nil {
				t.Fatal("injected acknowledgement rejection did not fail")
			}
			submissionPilotState(t, h, e, m, "audit-start", evalstore.SubmissionIntent, "intent")
			if _, err := h.pool.Exec(t.Context(), `DROP TRIGGER pilot_ack ON eval_suboperations; DROP FUNCTION pilot_reject_ack()`); err != nil {
				t.Fatal(err)
			}
			if err := h.driver.Reconcile(t.Context(), h.get(t, e.ID), m, claim); err != nil {
				t.Fatal(err)
			}
			if got := submissionPilotState(t, h, e, m, "audit-start", evalstore.SubmissionAccepted, "succeeded"); !bytes.Equal(got, request) {
				t.Fatal("rollback retry changed the start request")
			}
			assertSubmissionPilotReplay(t, h, a)
		})
	}
}
