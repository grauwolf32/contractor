package scheduler

import (
	"maps"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/settingsstore"
)

func applyProfileLimits(t *testing.T, c *modelCapacity, revision uint64, limits settingsstore.ModelLimits) {
	t.Helper()
	digest := "sha256:" + strings.Repeat("a", 64)
	settings := settingsstore.SchedulerSettings{ModelLimits: limits, CatalogDigest: digest, MaxConcurrentToolRuns: 2, Revision: revision, UpdatedAt: time.Unix(1, 0)}
	if _, err := c.apply(settings, settingsstore.ModelInventory{Digest: digest, Defaults: limits}); err != nil {
		t.Fatal(err)
	}
}

func TestModelCapacityAtomicMixedGrant(t *testing.T) {
	var c modelCapacity
	applyProfileLimits(t, &c, 1, settingsstore.ModelLimits{"a": 1, "b": 4})
	a, ok := c.reserve("a", "first", profileSet{"a": true})
	if !ok {
		t.Fatal("A did not start")
	}
	both := profileSet{"a": true, "b": true}
	if _, ok = c.reserve("mixed", "second", both); ok || c.used["b"] != 0 {
		t.Fatal("partial grant")
	}
	b, ok := c.reserve("b", "third", profileSet{"b": true})
	if !ok {
		t.Fatal("unrelated B blocked")
	}
	c.release(a)
	mixed, ok := c.reserve("mixed", "second", both)
	if !ok || !maps.Equal(c.used, map[string]int{"a": 1, "b": 2}) {
		t.Fatalf("incorrect mixed ownership: %v", c.used)
	}
	c.release(b)
	c.release(mixed)
	if len(c.grants) != 0 || c.used["a"] != 0 || c.used["b"] != 0 {
		t.Fatalf("leaked places: %v", c.used)
	}
}
