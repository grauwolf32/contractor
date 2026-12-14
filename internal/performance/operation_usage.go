package performance

import (
	"context"
	"errors"
	"slices"
	"sync"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/exactinteger"
)

// OperationUsage is owned by a single Server generation. It is never sampled
// into the collector's frame ring or durable history.
type OperationUsage struct {
	mu       sync.Mutex
	start    time.Time
	keys     map[string]int
	rows     []OperationTotals
	overflow bool
}

type OperationTotals struct {
	Ref            string  `json:"ref"`
	Succeeded      uint64  `json:"succeeded"`
	Failed         uint64  `json:"failed"`
	Errors         uint64  `json:"errors"`
	Cancelled      uint64  `json:"cancelled"`
	Deadlines      uint64  `json:"deadlines"`
	ElapsedSeconds float64 `json:"elapsedSeconds"`
}

type OperationSnapshot struct {
	Since time.Time         `json:"since"`
	Rows  []OperationTotals `json:"rows"`
}

// NewOperationUsage receives the immutable registered set before dispatch starts.
func NewOperationUsage(refs []string, start time.Time) *OperationUsage {
	u := &OperationUsage{start: start.UTC(), keys: make(map[string]int, len(refs))}
	for _, ref := range refs {
		if _, ok := u.keys[ref]; ok || ref == "" {
			continue
		}
		u.keys[ref] = len(u.rows)
		u.rows = append(u.rows, OperationTotals{Ref: ref})
	}
	return u
}

// Observe drops unknown dimensions and never retains the error or call.
func (u *OperationUsage) Observe(ref string, elapsed time.Duration, failed bool, err error) {
	index, ok := u.keys[ref]
	if !ok {
		return
	}
	deadline := errors.Is(err, context.DeadlineExceeded)
	cancelled := errors.Is(err, context.Canceled)
	u.mu.Lock()
	defer u.mu.Unlock()
	row := &u.rows[index]
	if u.overflow || row.Succeeded+row.Failed+row.Errors+row.Cancelled+row.Deadlines >= exactinteger.Max || elapsed < 0 || row.ElapsedSeconds+elapsed.Seconds() > exactinteger.Max {
		u.overflow = true
		return
	}
	switch {
	case deadline:
		row.Deadlines++
	case cancelled:
		row.Cancelled++
	case err != nil:
		row.Errors++
	case failed:
		row.Failed++
	default:
		row.Succeeded++
	}
	row.ElapsedSeconds += elapsed.Seconds()
}

func (u *OperationUsage) snapshot() *OperationSnapshot {
	if u == nil {
		return nil
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.overflow || len(u.rows) == 0 {
		return nil
	}
	return &OperationSnapshot{Since: u.start, Rows: slices.Clone(u.rows)}
}
