package gatewayrecovery

import (
	"testing"
	"time"
)

func (f *fixture) checkStatus(t *testing.T, run, phase string, delay time.Duration) {
	t.Helper()
	status, err := f.s.ReadStatus(t.Context(), run, "stage-"+run)
	if err != nil || status == nil || status.Phase != phase {
		t.Fatalf("%s: want %s, got %+v (%v)", run, phase, status, err)
	}
	if delay == 0 {
		if status.NextRetryAt != nil {
			t.Fatalf("%s: advertised an unscheduled retry at %s", run, *status.NextRetryAt)
		}
	} else if status.NextRetryAt == nil || !status.NextRetryAt.Equal(f.now.Add(delay)) {
		t.Fatalf("%s: want retry after %s, got %v", run, delay, status.NextRetryAt)
	}
}

func TestPeriodicRecoveryKeepsSingleProbeAndReopensWithoutRetry(t *testing.T) {
	f := memoryFixture(t)
	a := f.participant(t, "a", f.route)
	b := f.participant(t, "b", f.route)
	update(t, a, "initial", "failed")
	f.checkStatus(t, "a", "backoff", time.Second)
	f.now = f.now.Add(5*time.Minute - time.Second)
	if !update(t, a, "slow", "acquire").Allowed {
		t.Fatal("late fast probe denied")
	}
	f.checkStatus(t, "a", "checking", 0)
	f.now = f.now.Add(time.Second)
	if update(t, b, "other", "acquire").Allowed {
		t.Fatal("overlap at phase boundary")
	}
	f.checkStatus(t, "b", "checking", 0)
	update(t, a, "slow", "failed")
	f.checkStatus(t, "a", "periodic", time.Minute)
	f.now = f.now.Add(59 * time.Second)
	update(t, a, "slow", "failed") // lost acknowledgement must not postpone recovery
	if update(t, b, "other", "acquire").Allowed {
		t.Fatal("periodic probe granted early")
	}
	f.checkStatus(t, "b", "periodic", time.Second)
	f.now = f.now.Add(time.Second)
	if !update(t, b, "other", "acquire").Allowed || update(t, a, "third", "acquire").Allowed {
		t.Fatal("expected one due probe")
	}
	update(t, b, "other", "failed")
	f.checkStatus(t, "a", "periodic", time.Minute)
	f.now = f.now.Add(time.Minute)
	if !update(t, a, "third", "acquire").Allowed {
		t.Fatal("next automatic probe denied")
	}
	update(t, a, "third", "succeeded")
	if !update(t, b, "next", "acquire").Allowed {
		t.Fatal("peer still blocked")
	}
	for _, run := range []string{"a", "b"} {
		if status, err := f.s.ReadStatus(t.Context(), run, "stage-"+run); err != nil || status != nil {
			t.Fatalf("recovered %s: %+v %v", run, status, err)
		}
	}
}

func TestPeriodicRecoveryQueuedAfterCancellation(t *testing.T) {
	f := memoryFixture(t)
	p := f.participant(t, "a", f.route)
	update(t, p, "initial", "failed")
	f.now = f.now.Add(5 * time.Minute)
	if !update(t, p, "probe", "acquire").Allowed {
		t.Fatal("periodic probe denied")
	}
	update(t, p, "probe", "failed")
	f.s.EndStage("a", "stage-a")
	admit := func(run string, want bool) {
		t.Helper()
		ok, err := f.s.Admit(t.Context(), run, "stage-"+run, []Route{f.route})
		if ok != want || err != nil {
			t.Fatalf("admission %s: %v %v", run, ok, err)
		}
	}
	admit("b", false)
	f.checkStatus(t, "b", "periodic", time.Minute)
	f.now = f.now.Add(time.Minute)
	admit("b", true)
	admit("c", false)
	f.checkStatus(t, "c", "periodic", 0)
	f.s.Activate("b", "stage-b")
	b := newAllocationParticipant(t, f.s, "b", "stage-b", f.route)
	if !update(t, b, "reserved", "acquire").Allowed {
		t.Fatal("reserved probe denied")
	}
	f.checkStatus(t, "c", "checking", 0)
	update(t, b, "reserved", "succeeded")
	admit("c", true)
}

func TestPeriodicRecoveryLateSuccessAndRetryAfter(t *testing.T) {
	f := memoryFixture(t)
	p := f.participant(t, "a", f.route)
	update(t, p, "first", "failed")
	f.now = f.now.Add(299 * time.Second)
	if !update(t, p, "in-flight", "acquire").Allowed {
		t.Fatal("probe denied")
	}
	f.now = f.now.Add(2 * time.Second)
	f.checkStatus(t, "a", "checking", 0)
	update(t, p, "in-flight", "succeeded")
	if status, err := f.s.ReadStatus(t.Context(), "a", "stage-a"); err != nil || status != nil {
		t.Fatal("valid late success ignored")
	}
	update(t, p, "second", "failed")
	f.now = f.now.Add(5 * time.Minute)
	for _, hint := range []struct{ seconds, want int }{{1, 60}, {90, 90}, {800, 300}} {
		id := f.now.String()
		if !update(t, p, id, "acquire").Allowed {
			t.Fatal("automatic probe denied")
		}
		if _, err := p.Update(t.Context(), Request{RequestID: id, Action: "failed", Code: "gateway_rate_limited", RetryAfterSeconds: float64(hint.seconds)}); err != nil {
			t.Fatal(err)
		}
		delay := time.Duration(hint.want) * time.Second
		f.checkStatus(t, "a", "periodic", delay)
		f.now = f.now.Add(delay)
	}
}
