package gatewayrecovery

import (
	"testing"
	"time"
)

func TestRecoveryWaitAfterLostAcknowledgement(t *testing.T) {
	f := memoryFixture(t)
	p := f.participant(t, "one", f.route)
	if !update(t, p, "request", "acquire").Allowed {
		t.Fatal("initial request denied")
	}
	update(t, p, "request", "failed")
	update(t, p, "request", "released")
	f.now = f.now.Add(time.Second)
	reason, _ := f.s.Waiting("one", "stage-one")
	state := f.s.routes[f.route.Key()]
	allowed, err := f.s.Admit(t.Context(), "next", "stage-next", []Route{f.route})
	if err != nil {
		t.Fatal(err)
	}
	if reason != "" || state.waiters != 0 || !state.blocked || !allowed {
		t.Error("abandoned request kept a recovery wait")
	}
}

func TestRecoveryLateAcknowledgement(t *testing.T) {
	for _, terminal := range []string{"succeeded", "finished", "released"} {
		t.Run(terminal, func(t *testing.T) {
			f := memoryFixture(t)
			p := f.participant(t, "one", f.route)
			if !update(t, p, "old", "acquire").Allowed {
				t.Fatal("old request denied")
			}
			update(t, p, "old", terminal)
			if !update(t, p, "new", "acquire").Allowed {
				t.Fatal("new request denied")
			}
			update(t, p, "new", "failed")
			before, _ := f.s.Waiting("one", "stage-one")
			update(t, p, "old", terminal)
			after, _ := f.s.Waiting("one", "stage-one")
			if before == "" || before != after {
				t.Error("redelivery cleared newer wait")
			}
		})
	}
}

func TestRecoveryDuplicateFailureAfterRecovery(t *testing.T) {
	f := memoryFixture(t)
	a := f.participant(t, "a", f.route)
	b := f.participant(t, "b", f.route)
	if !update(t, a, "outage-1", "acquire").Allowed {
		t.Fatal("initial request denied")
	}
	update(t, a, "outage-1", "failed")
	f.now = f.now.Add(time.Second)
	if !update(t, a, "probe", "acquire").Allowed {
		t.Fatal("no probe")
	}
	update(t, a, "probe", "succeeded")
	if !update(t, b, "outage-2", "acquire").Allowed {
		t.Fatal("recovery failed")
	}
	update(t, b, "outage-2", "failed")
	s := f.s.routes[f.route.Key()]
	before, _ := f.s.Waiting("a", "stage-a")
	if s.waiters != 1 || before != "" {
		t.Fatal("unexpected state before duplicate")
	}
	count := s.failures
	update(t, a, "outage-1", "failed")
	after, _ := f.s.Waiting("a", "stage-a")
	if after != "" || s.waiters != 1 || s.failures != count {
		t.Error("a duplicate failure recreated an old wait during an independent outage")
	}
}

func TestRecoveryStatusForUnusedModel(t *testing.T) {
	f := memoryFixture(t)
	aux := f.route
	aux.Model = "aux"
	ctx := t.Context()
	if ok, err := f.s.Admit(ctx, "one", "stage-one", []Route{f.route, aux}); err != nil || !ok {
		t.Fatalf("admit %t: %v", ok, err)
	}
	for _, route := range []Route{f.route, aux} {
		if err := f.s.Bind(ctx, "worker-one", "one", "stage-one", route, false); err != nil {
			t.Fatal(err)
		}
	}
	f.s.Activate("one", "stage-one")
	p := &allocationParticipant{f.s, "worker-one", f.route.Model}
	peer := f.participant(t, "two", aux)
	if !update(t, peer, "x", "acquire").Allowed {
		t.Fatal("peer denied")
	}
	if _, err := peer.Update(ctx, Request{RequestID: "x", Action: "failed", Code: "gateway_timeout"}); err != nil {
		t.Fatal(err)
	}
	f.now = f.now.Add(f.s.policy.AutomaticWindow + time.Second)
	if !update(t, p, "y", "acquire").Allowed {
		t.Fatal("primary denied")
	}
	update(t, p, "y", "failed")
	cause, _ := f.s.Waiting("one", "stage-one")
	status, err := f.s.ReadStatus(ctx, "one", "stage-one")
	if err != nil || status == nil || cause != "model_unavailable" {
		t.Fatalf("fixture %q %v %v", cause, status, err)
	}
	if status.Code != cause || status.RequiresRetry {
		t.Errorf("wrong recovery for active wait: %+v", status)
	}
	if err := f.s.Retry(ctx, "owner", "one"); err != nil {
		t.Fatal(err)
	}
	if !f.s.routes[aux.Key()].automaticExpired(f.now) {
		t.Error("reset an unused route")
	}
	if ok, err := f.s.Admit(ctx, "queued", "stage-queued", []Route{aux}); err != nil || ok {
		t.Fatalf("queued admission %t: %v", ok, err)
	}
	pending, err := f.s.ReadStatus(ctx, "queued", "stage-queued")
	if err != nil || pending == nil || !pending.RequiresRetry || pending.Code != "gateway_timeout" {
		t.Fatalf("pending status %+v: %v", pending, err)
	}
	if err := f.s.Retry(ctx, "owner", "queued"); err != nil || f.s.routes[aux.Key()].automaticExpired(f.now) {
		t.Fatal("pending retry ignored admission route", err)
	}
}

func TestRecoveryWaitingAttemptChangesBeforeGrant(t *testing.T) {
	f := memoryFixture(t)
	p := f.participant(t, "a", f.route)
	update(t, p, "old", "failed")
	if update(t, p, "new", "acquire").Allowed {
		t.Fatal("expected wait")
	}
	update(t, p, "old", "released")
	state := f.s.routes[f.route.Key()]
	if state.waiters != 1 {
		t.Fatal("stale release removed new wait")
	}
	f.now = state.next
	if !update(t, p, "new", "acquire").Allowed {
		t.Fatal("no probe")
	}
	update(t, p, "new", "failed")
	next, until := state.next, state.automaticUntil
	update(t, p, "new", "released")
	update(t, p, "new", "released")
	if state.waiters != 0 || !state.blocked || state.probeID != "" || state.next != next || state.automaticUntil != until {
		t.Fatal("abandoned probe kept a wait or changed the retry window")
	}
}
