package scheduler

import (
	"context"
	"fmt"
	"maps"
	"sync"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

type profileSet map[string]bool

// Only effective consumers of this attempt contribute. Repeated aliases and
// roles collapse even when their credentials and budgets differ.
func stageProfiles(cfg resolved.ResolvedStageExecutionConfig, i settingsstore.ModelInventory) (profileSet, error) {
	ids := profileSet{}
	add := func(c resolved.ResolvedConsumerExecutionConfig) {
		ids[i.Profile(c.ModelPolicy.Model)] = true
		if p := c.SummarizerModelPolicy; p != nil {
			ids[i.Profile(p.InferencePolicy().Model)] = true
		}
		if p := c.CompactorModelPolicy; p != nil {
			ids[i.Profile(p.InferencePolicy().Model)] = true
		}
	}
	if cfg.Planner != nil {
		add(*cfg.Planner)
	}
	for _, c := range cfg.Agents {
		if c.ModelPolicy.Model != "" {
			add(c)
		}
	}
	if len(ids) == 0 || ids[""] {
		return nil, fmt.Errorf("effective model has no deployed profile")
	}
	return ids, nil
}

type capacityGrant struct {
	stage, claim string
	profiles     profileSet
}

// At most one grant per active model lane. Grants are process-local. No I/O
// occurs under mu and a stale release can only match its own grant pointer.
type modelCapacity struct {
	mu       sync.Mutex
	settings settingsstore.SchedulerSettings
	stopped  bool
	grants   map[string]*capacityGrant
	used     map[string]int
}

func (c *modelCapacity) apply(v settingsstore.SchedulerSettings, i settingsstore.ModelInventory) (map[resolved.LaneClass]int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !v.Valid() || v.CatalogDigest != i.Digest || !v.ModelLimits.SameProfiles(i.Defaults) {
		c.stopped = true
		return nil, settingsstore.ErrInvariant
	}
	if c.grants == nil {
		c.grants = map[string]*capacityGrant{}
		c.used = map[string]int{}
	}
	if v.Revision >= c.settings.Revision {
		v.ModelLimits = maps.Clone(v.ModelLimits)
		c.settings = v
		c.stopped = false
	}
	return map[resolved.LaneClass]int{resolved.LaneClassModel: c.settings.ModelLimits.Lanes(c.used), resolved.LaneClassTool: c.settings.MaxConcurrentToolRuns}, nil
}
func (c *modelCapacity) ready() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.settings.Revision > 0
}
func (c *modelCapacity) stop() { c.mu.Lock(); defer c.mu.Unlock(); c.stopped = true }
func (c *modelCapacity) lanes() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.settings.ModelLimits.Lanes(c.used)
}
func (c *modelCapacity) reserve(stage, claim string, profiles profileSet) (*capacityGrant, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if old := c.grants[stage]; old != nil {
		return old, old.claim == claim && maps.Equal(old.profiles, profiles)
	}
	if c.stopped || len(profiles) == 0 || len(c.grants) >= settingsstore.MaximumConcurrentRuns {
		return nil, false
	}
	for id := range profiles {
		if c.used[id] >= c.settings.ModelLimits[id] {
			return nil, false
		}
	}
	g := &capacityGrant{stage, claim, profiles}
	for id := range profiles {
		c.used[id]++
	}
	c.grants[stage] = g
	return g, true
}
func (c *modelCapacity) release(g *capacityGrant) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.grants[g.stage] != g {
		return
	}
	delete(c.grants, g.stage)
	for id := range g.profiles {
		c.used[id]--
	}
}

func (s *Scheduler) confirmCapacity(ctx context.Context, run runstore.WorkflowRun, stage string, batch []controlplane.Reservation) bool {
	ids := profileSet{}
	for _, route := range admissionModelRoutes(run.OwnerID, batch) {
		ids[s.options.Inventory.Profile(route.Model)] = true
	}
	claim, err := claimIDForRun(ctx, run.RunID)
	s.capacity.mu.Lock()
	defer s.capacity.mu.Unlock()
	g := s.capacity.grants[stage]
	return err == nil && g != nil && g.claim == claim && maps.Equal(ids, g.profiles)
}
