package performance

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
)

func TestSharedServerOperationUsage(t *testing.T) {
	var want OperationSnapshot
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-usage.json"), &want); err != nil {
		t.Fatal(err)
	}
	u := NewOperationUsage([]string{"artifact-copy@1", "document-merge@2"}, want.Since)
	for i, err := range []error{nil, nil, nil, errors.New("private reason"), context.Canceled, context.DeadlineExceeded} {
		u.Observe("artifact-copy@1", 250*time.Millisecond, i >= 2, err)
	}
	if got := u.snapshot(); !reflect.DeepEqual(got, &want) {
		t.Fatalf("usage = %+v", got)
	}
}

func TestOperationUsageSnapshot(t *testing.T) {
	clock := newFakeClock()
	start := clock.Now()
	u := NewOperationUsage([]string{"copy@1"}, start)
	collector := New(Options{Clock: clock, Operations: u})
	service := NewReadService(true, collector, nil, nil, clock.Now)
	empty := service.Snapshot()
	u.Observe("unknown", time.Second, false, nil)
	var wg sync.WaitGroup
	for range 64 {
		wg.Go(func() { u.Observe("copy@1", time.Second, false, nil); _ = service.Snapshot() })
	}
	wg.Wait()
	clock.advance(time.Minute)
	result := service.Snapshot()
	if len(result.OperationUsage.Rows) != 1 || result.OperationUsage.Rows[0].Succeeded != 64 || result.OperationUsage.Rows[0].ElapsedSeconds != 64 || result.OperationUsage.Since != start.UTC() || empty.OperationUsage.Rows[0].Succeeded != 0 {
		t.Fatal("unexpected usage or mutable snapshot")
	}
	if NewReadService(false, collector, nil, nil, clock.Now).Snapshot().OperationUsage != nil || NewReadService(true, nil, nil, nil, clock.Now).Snapshot().OperationUsage != nil {
		t.Fatal("unavailable counters must be absent")
	}
	reset := NewReadService(true, New(Options{Clock: clock, Operations: NewOperationUsage([]string{"copy@1"}, clock.Now())}), nil, nil, clock.Now).Snapshot()
	if reset.Generation == result.Generation || !reset.OperationUsage.Since.After(start) || reset.OperationUsage.Rows[0].Succeeded != 0 {
		t.Fatal("generation did not reset")
	}
	u.rows[0].Succeeded = exactinteger.Max
	u.Observe("copy@1", 1, false, nil)
	if u.snapshot() != nil {
		t.Fatal("overflow should withhold measurements")
	}
}
