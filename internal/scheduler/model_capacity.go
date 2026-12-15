package scheduler

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

type profileSet map[string]bool

// Only effective consumers of this attempt contribute. Repeated aliases and
// roles collapse even when their credentials and budgets differ.
func stageProfiles(cfg resolved.ResolvedStageExecutionConfig, i settingsstore.ModelInventory) (profileSet, error) {
	ids := profileSet{}
	cfg.VisitModelRoutes(func(alias, _ string) { ids[i.Profile(alias)] = true })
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
	tools    int
	blocked  map[string]capacityWait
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
	if v.Revision > c.settings.Revision || c.stopped {
		c.blocked = map[string]capacityWait{}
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
func (c *modelCapacity) reserve(stage, claim string, profiles profileSet, wait capacityWait) (*capacityGrant, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if old := c.grants[stage]; old != nil {
		return old, old.claim == claim && maps.Equal(old.profiles, profiles)
	}
	if c.stopped || len(profiles) == 0 {
		return nil, false
	}
	full := false
	for id := range profiles {
		if c.used[id] >= c.settings.ModelLimits[id] {
			if wait.run != "" && c.settings.ModelLimits[id] > 0 {
				c.blocked[id] = wait
			}
			full = true
		}
	}
	if full || len(c.grants) >= settingsstore.MaximumConcurrentRuns {
		return nil, false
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
		if c.used[id] < c.settings.ModelLimits[id] {
			delete(c.blocked, id)
		}
	}
}

// allocationModels lists the inference aliases executed through an allocation.
// Capacity and Gateway recovery both include Worker auxiliaries.
func allocationModels(r controlplane.Reservation) []string {
	cfg := r.ResolvedRuntimeConfig
	if cfg == nil || cfg.ModelFree {
		return nil
	}
	models := []string{cfg.ModelPolicy.Model}
	for _, policy := range []*contracts.ResolvedModelPolicy{cfg.SummarizerModelPolicy, cfg.CompactorModelPolicy} {
		if policy != nil {
			if model := policy.InferencePolicy().Model; !slices.Contains(models, model) {
				models = append(models, model)
			}
		}
	}
	return models
}

func (s *Scheduler) confirmCapacity(ctx context.Context, runID, stage string, planner *resolved.ResolvedConsumerExecutionConfig, batch []controlplane.Reservation) bool {
	ids := profileSet{}
	for _, r := range batch {
		for _, model := range allocationModels(r) {
			ids[s.options.Inventory.Profile(model)] = true
		}
		// Planner compaction consumes a profile but runs outside the executor's
		// Gateway recovery routes (PLN-R135). Its policy stays on the Stage.
		if r.AgentTemplate.Runtime.IsPlanner() && planner != nil && planner.CompactorModelPolicy != nil {
			ids[s.options.Inventory.Profile(planner.CompactorModelPolicy.InferencePolicy().Model)] = true
		}
	}
	claim, err := claimIDForRun(ctx, runID)
	s.capacity.mu.Lock()
	defer s.capacity.mu.Unlock()
	g := s.capacity.grants[stage]
	return err == nil && g != nil && g.claim == claim && maps.Equal(ids, g.profiles)
}

type capacityWait struct {
	run   string
	until time.Time
}

func (c *modelCapacity) forget(run string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for id, last := range c.blocked {
		if last.run == run {
			delete(c.blocked, id)
		}
	}
}
func (c *modelCapacity) toolLane(delta int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.tools += delta
}
func (s *Scheduler) CapacityObservation() *settingsstore.CapacityObservation {
	return s.capacity.observe(s.now())
}
func (c *modelCapacity) observe(now time.Time) *settingsstore.CapacityObservation {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.stopped || c.settings.Revision == 0 {
		return nil
	}
	v := &settingsstore.CapacityObservation{Revision: strconv.FormatUint(c.settings.Revision, 10), CatalogDigest: c.settings.CatalogDigest, ObservedAt: now.UTC(), ToolLanes: c.tools, Profiles: make(map[string]settingsstore.ProfileOccupancy, len(c.settings.ModelLimits))}
	for id := range c.settings.ModelLimits {
		value := settingsstore.ProfileOccupancy{Occupied: c.used[id]}
		if last, ok := c.blocked[id]; ok {
			if now.Before(last.until) {
				value.BlockedRunID = last.run
			} else {
				delete(c.blocked, id)
			}
		}
		v.Profiles[id] = value
	}
	return v
}
