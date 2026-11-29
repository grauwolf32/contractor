package evalservice

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalstore"
	"github.com/grauwolf32/contractor/internal/runservice"
)

// A slow creation retains its ordinary durable intent. Expiry is injected at
// the Run service boundary; no elapsed-time assertion or sleeping is needed.
type budgetedMemberRuns struct {
	RunCreator
	key        string
	expire     context.CancelFunc
	cancelTick context.CancelFunc
	contexts   []context.Context
}

func (r *budgetedMemberRuns) CreatePublic(ctx context.Context, p runservice.PublicCreateParams) (runservice.CreateResult, error) {
	r.contexts = append(r.contexts, ctx)
	if p.IdempotencyKey == r.key {
		if r.expire != nil {
			r.expire()
		} else {
			// The original implementation has no child: exhausting this
			// observation exhausts the whole tick instead.
			r.cancelTick()
		}
		return runservice.CreateResult{}, context.DeadlineExceeded
	}
	return r.RunCreator.CreatePublic(ctx, p)
}

func TestSharedPostgresMemberTimeoutPreservesSiblingProgressAndBudgetStop(t *testing.T) {
	for _, stop := range []string{"wall", "tokens"} {
		t.Run(stop, func(t *testing.T) {
			h := newHarness(t)
			e := h.create(t, "workflow")
			var draft evaldomain.Draft
			if err := json.Unmarshal(e.Draft.Bytes(), &draft); err != nil {
				t.Fatal(err)
			}
			draft.Budgets.MaxInFlight = 2
			limit := int64(1000000)
			draft.Budgets.MaxObservedTotalTokens = &limit
			doc := frozen(t, "DraftUpdate", evaldomain.DraftUpdate{Name: e.Name, Draft: draft})
			if err := h.service.tx(t.Context(), func(st *evalstore.Store) error {
				_, err := st.UpdateDraft(t.Context(), h.scope, e.ID, doc, identity(t, "budget", e.Revision, doc))
				return err
			}); err != nil {
				t.Fatal(err)
			}
			h.command(t, h.get(t, e.ID), "prepare")
			tick(t, h.coordinator(t, "prepare"))
			e = h.get(t, e.ID)
			h.command(t, e, "start")
			tick(t, h.coordinator(t, "admit"))
			store := evalstore.NewPostgresStore(h.pool, artifactpgtest.NewStorage())
			candidates, err := store.ReconciliationCandidates(t.Context(), e.OwnerID, e.ID, 10)
			if err != nil || len(candidates) != 2 {
				t.Fatalf("candidates: %v, %v", candidates, err)
			}
			member, err := store.Member(t.Context(), e.OwnerID, e.ID, candidates[0])
			if err != nil {
				t.Fatal(err)
			}
			runs := &budgetedMemberRuns{RunCreator: h.run.RunCreator, key: member.SubmissionKey + "-run-create"}
			h.driver.Runs = runs
			h.service.memberContext = func(ctx context.Context, pending int) (context.Context, context.CancelFunc) {
				child, cancel := memberObservationContext(ctx, pending)
				parentDeadline, _ := ctx.Deadline()
				childDeadline, bounded := child.Deadline()
				if !bounded || !childDeadline.Before(parentDeadline) {
					t.Error("member budget does not reserve tick time")
				}
				runs.expire = cancel
				return child, cancel
			}
			c := h.coordinator(t, "observe")
			observe := func() {
				t.Helper()
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				runs.expire = nil
				runs.cancelTick = cancel
				_, err := c.RunOnce(ctx)
				if !errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("member timeout not reported: %v", err)
				}
			}
			// The first member exhausts its child; the second still creates a
			// Run, then settles and publishes on the next observation.
			observe()
			h.finishRuns(t)
			observe()
			if got := publishedTerminal(t, h, e); got != 1 {
				t.Fatalf("published terminals = %d, want 1", got)
			}
			if got := count(t, h.pool, "eval_submissions"); got <= 2 {
				t.Fatal("timeout blocked new admission")
			}
			sub, err := store.Submission(t.Context(), e.OwnerID, e.ID, member.MemberID)
			if err != nil || sub.State != evalstore.SubmissionIntent {
				t.Fatalf("uncertain intent lost: %+v %v", sub, err)
			}
			op, err := store.Suboperation(t.Context(), e.OwnerID, e.ID, member.MemberID, "run-create")
			if err != nil || op.State != "intent" || op.Key != runs.key {
				t.Fatalf("replay identity lost: %+v %v", op, err)
			}
			e = h.get(t, e.ID)
			if stop == "wall" {
				h.service.now = func() time.Time { return e.DeadlineAt.Add(time.Second) }
			} else {
				if e.TokenLimit == nil {
					t.Fatal("fixture needs a token budget")
				}
				claims, err := store.Claim(t.Context(), "observe-tokens", time.Minute, 1)
				if err != nil || len(claims) != 1 {
					t.Fatalf("claim: %v %v", claims, err)
				}
				if err := h.service.tx(t.Context(), func(st *evalstore.Store) error {
					return st.RecoverMember(scope(e), e.ID, member.MemberID, claims[0]).ObserveTokens(t.Context(), *e.TokenLimit)
				}); err != nil {
					t.Fatal(err)
				}
				if err := store.ReleaseClaim(t.Context(), claims[0]); err != nil {
					t.Fatal(err)
				}
			}
			observe()
			if current := h.get(t, e.ID); current.State != evaldomain.StateCancelling {
				t.Fatalf("%s budget did not stop Eval: %s", stop, current.State)
			}
			h.finishRuns(t)
			observe()
			if got := publishedTerminal(t, h, e); got < 2 {
				t.Fatalf("siblings did not drain: %d", got)
			}
			if len(runs.contexts) < 2 || runs.contexts[0] == runs.contexts[1] {
				t.Fatal("members shared an observation context")
			}
			for _, ctx := range runs.contexts {
				if _, bounded := ctx.Deadline(); !bounded {
					t.Fatal("member context has no deadline")
				}
				if ctx.Err() == nil {
					t.Fatal("observation context was not joined/cancelled")
				}
			}
			// Recovery replays the retained intent and drains the last slot.
			h.driver.Runs = h.run.RunCreator
			for n := 0; n < 10 && h.get(t, e.ID).State != evaldomain.StateCancelled; n++ {
				tick(t, c)
				h.finishRuns(t)
			}
			if current := h.get(t, e.ID); current.State != evaldomain.StateCancelled || current.Outstanding != 0 {
				t.Fatalf("recovery did not drain: %+v", current)
			}
		})
	}
}
