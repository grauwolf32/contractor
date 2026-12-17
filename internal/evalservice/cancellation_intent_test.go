package evalservice

import (
	"context"
	"testing"

	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalstore"
)

func TestNativeCancellationRequiresExecutionID(t *testing.T) {
	// Neither adapter has a database or domain client. Invalid input must
	// return the conflict before consulting any journal or invoking a client.
	adapters := []struct {
		name   string
		cancel func(context.Context, evalstore.Experiment, evalstore.Member, evalstore.Claim, evalstore.Submission) error
	}{
		{"run", (&workflowAdapter{}).Cancel},
		{"audit", (&auditAdapter{}).Cancel},
	}
	for _, adapter := range adapters {
		t.Run(adapter.name, func(t *testing.T) {
			err := adapter.cancel(context.Background(), evalstore.Experiment{}, evalstore.Member{}, evalstore.Claim{}, evalstore.Submission{})
			if !evaldomain.IsCode(err, "eval_member_conflict") {
				t.Fatalf("got %v, want eval_member_conflict", err)
			}
		})
	}
}
