package evalservice

import (
	"context"
	"testing"
	"time"
)

func TestMemberObservationBudgetReservesTickAndPropagatesCancellation(t *testing.T) {
	parent, cancelParent := context.WithTimeout(t.Context(), time.Hour)
	defer cancelParent()
	deadline, _ := parent.Deadline()
	first, cancelFirst := memberObservationContext(parent, 20)
	defer cancelFirst()
	last, cancelLast := memberObservationContext(parent, 1)
	defer cancelLast()
	firstDeadline, firstBounded := first.Deadline()
	lastDeadline, lastBounded := last.Deadline()
	if !firstBounded || !lastBounded || !firstDeadline.Before(lastDeadline) || !lastDeadline.Before(deadline) {
		t.Fatal("member deadlines must leave a larger share when fewer observations remain, and reserve tick time")
	}
	cancelFirst()
	if first.Err() != context.Canceled || parent.Err() != nil || last.Err() != nil {
		t.Fatal("child cancellation escaped its observation")
	}
	cancelParent()
	if last.Err() != context.Canceled {
		t.Fatal("parent cancellation did not reach the observation")
	}
}
