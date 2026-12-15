package scheduler

import (
	"errors"
	"fmt"
	"maps"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runstore"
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
	a, ok := c.reserve("a", "first", profileSet{"a": true}, capacityWait{})
	if !ok {
		t.Fatal("A did not start")
	}
	both := profileSet{"a": true, "b": true}
	if _, ok = c.reserve("mixed", "second", both, capacityWait{}); ok || c.used["b"] != 0 {
		t.Fatal("partial grant")
	}
	b, ok := c.reserve("b", "third", profileSet{"b": true}, capacityWait{})
	if !ok {
		t.Fatal("unrelated B blocked")
	}
	c.release(a)
	mixed, ok := c.reserve("mixed", "second", both, capacityWait{})
	if !ok || !maps.Equal(c.used, map[string]int{"a": 1, "b": 2}) {
		t.Fatalf("incorrect mixed ownership: %v", c.used)
	}
	c.release(b)
	c.release(mixed)
	if len(c.grants) != 0 || c.used["a"] != 0 || c.used["b"] != 0 {
		t.Fatalf("leaked places: %v", c.used)
	}
}

func TestModelCapacityDrain(t *testing.T) {
	var c modelCapacity
	applyProfileLimits(t, &c, 1, settingsstore.ModelLimits{"a": 1, "b": 4})
	b := profileSet{"b": true}
	var holds []*capacityGrant
	for i := range 4 {
		g, ok := c.reserve(fmt.Sprint(i), "first", b, capacityWait{})
		if !ok {
			t.Fatal("failed to fill the original window")
		}
		holds = append(holds, g)
	}
	applyProfileLimits(t, &c, 2, settingsstore.ModelLimits{"a": 1, "b": 1})
	applyProfileLimits(t, &c, 1, settingsstore.ModelLimits{"a": 1, "b": 4})
	a, ok := c.reserve("a", "second", profileSet{"a": true}, capacityWait{})
	if !ok || c.lanes() != 5 {
		t.Fatalf("A lost its lane while B drained: %v", c.used)
	}
	for i, g := range holds {
		if _, ok := c.reserve("new", "last", b, capacityWait{}); ok {
			t.Fatalf("admitted B after %d releases", i)
		}
		c.release(g)
	}
	if c.lanes() != 2 {
		t.Fatal("excess lanes retained")
	}
	next, ok := c.reserve("new", "last", b, capacityWait{})
	if !ok {
		t.Fatal("B did not reopen")
	}
	c.release(next)
	c.release(a)
}

func TestModelCapacityOwnership(t *testing.T) {
	var c modelCapacity
	applyProfileLimits(t, &c, 1, settingsstore.ModelLimits{"a": 1, "b": 1})
	both := profileSet{"a": true, "b": true}
	first, _ := c.reserve("same", "one", both, capacityWait{})
	if g, ok := c.reserve("same", "one", both, capacityWait{}); !ok || g != first {
		t.Fatal("re-entry consumed a second grant")
	}
	if _, ok := c.reserve("same", "two", both, capacityWait{}); ok {
		t.Fatal("claim takeover")
	}
	if _, ok := c.reserve("same", "one", profileSet{"a": true}, capacityWait{}); ok {
		t.Fatal("set mutation")
	}
	c.release(first)
	next, ok := c.reserve("same", "two", both, capacityWait{})
	if !ok {
		t.Fatal("successor refused")
	}
	var wg sync.WaitGroup
	for range 64 {
		wg.Go(func() { c.release(first) })
	}
	wg.Wait()
	if len(c.grants) != 1 || c.used["a"] != 1 || c.used["b"] != 1 {
		t.Fatal("stale release crossed claim boundary")
	}
	for range 64 {
		wg.Go(func() { c.release(next) })
	}
	wg.Wait()
	if len(c.grants) != 0 || c.used["a"] != 0 || c.used["b"] != 0 {
		t.Fatal("duplicate completion decremented twice")
	}
}

func TestModelCapacityDeferral(t *testing.T) {
	var c modelCapacity
	limits := settingsstore.ModelLimits{}
	for i := range 32 {
		limits[fmt.Sprintf("p%d", i)] = 32
	}
	limits["p0"] = 1
	applyProfileLimits(t, &c, 1, limits)
	if c.lanes() != 32 {
		t.Fatal("uncapped lane count")
	}
	a, _ := c.reserve("held", "owner-1", profileSet{"p0": true}, capacityWait{})
	var wg sync.WaitGroup
	for i := range 200 {
		wg.Go(func() {
			set := profileSet{"p1": true}
			if i%2 == 0 {
				set["p0"] = true
			}
			if _, ok := c.reserve(fmt.Sprint(i), fmt.Sprint("owner-", i%2+1), set, capacityWait{}); ok && i%2 == 0 {
				t.Error("charged partially blocked mixed stage")
			}
		})
	}
	wg.Wait()
	if len(c.grants) != 32 || c.used["p1"] != 31 || c.used["p0"] != 1 {
		t.Fatalf("ceiling: %d %v", len(c.grants), c.used)
	}
	c.release(a)
	for _, g := range c.grants {
		c.release(g)
	}
	if len(c.grants) != 0 || c.used["p1"] != 0 || c.used["p0"] != 0 {
		t.Fatal("leaked ownership")
	}
}

func TestModelCapacityRecovery(t *testing.T) {
	h := newDeferredPlacementHarness(t, t.Context(), nil)
	s := h.scheduler
	if _, err := s.readLaneLimits(t.Context()); err != nil {
		t.Fatal(err)
	}
	hold, ok := s.capacity.reserve("held", "another-owner", profileSet{"*": true}, capacityWait{})
	if !ok {
		t.Fatal("initial grant")
	}
	if worked, err := s.RunOnce(t.Context()); !worked || !errors.Is(err, ErrDeferred) {
		t.Fatalf("saturation: %v %v", worked, err)
	}
	stages, err := h.store.ListStageExecutions(t.Context(), "run-1")
	if err != nil || len(stages) != 1 || stages[0].AdmittedAt != nil {
		t.Fatalf("premature admission: %d %v", len(stages), err)
	}
	allocations, err := h.store.ListStageAllocations(t.Context(), stages[0].StageExecutionID)
	if err != nil || len(allocations) != 0 {
		t.Fatalf("premature placement: %d %v", len(allocations), err)
	}
	s.capacity.stop()
	s.capacity.release(hold)
	if _, ok = s.capacity.reserve("other", "new", profileSet{"*": true}, capacityWait{}); ok {
		t.Fatal("failed refresh admitted work")
	}
	if _, err := s.readLaneLimits(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, ok = s.capacity.reserve("other", "new", profileSet{"*": true}, capacityWait{}); !ok {
		t.Fatal("same revision failed to recover")
	}
}

func TestModelCapacityVariant(t *testing.T) {
	inv := settingsstore.ModelInventory{Aliases: map[string]string{"planner": "a", "worker": "a", "compact": "b", "strong": "c"}}
	p := contracts.ResolvedModelPolicy{Model: "planner"}
	worker := resolved.ResolvedConsumerExecutionConfig{ModelPolicy: contracts.ResolvedModelPolicy{Model: "worker"}, SummarizerModelPolicy: &contracts.ResolvedModelPolicy{Model: "budget", ModelSource: &p}}
	config := resolved.ResolvedStageExecutionConfig{Planner: &resolved.ResolvedConsumerExecutionConfig{ModelPolicy: p}, Agents: map[string]resolved.ResolvedConsumerExecutionConfig{"worker": worker, "tool": {}}}
	check := func(want profileSet) {
		t.Helper()
		got, err := stageProfiles(config, inv)
		if err != nil || !maps.Equal(got, want) {
			t.Fatalf("effective set: %v %v", got, err)
		}
	}
	check(profileSet{"a": true})
	worker.CompactorModelPolicy = &contracts.ResolvedModelPolicy{Model: "compact"}
	config.Agents["worker"] = worker
	check(profileSet{"a": true, "b": true})
	config.Planner = nil
	worker = resolved.ResolvedConsumerExecutionConfig{ModelPolicy: contracts.ResolvedModelPolicy{Model: "strong"}}
	config.Agents["worker"] = worker
	check(profileSet{"c": true})
	delete(inv.Aliases, "strong")
	if _, err := stageProfiles(config, inv); err == nil {
		t.Fatal("unknown route admitted")
	}
}

func TestModelCapacityObservation(t *testing.T) {
	now := time.Unix(1, 0)
	var s Scheduler
	c := &s.capacity
	if c.observe(now) != nil {
		t.Fatal("uninitialized")
	}
	applyProfileLimits(t, c, 1, settingsstore.ModelLimits{"a": 1, "b": 4})
	both := profileSet{"a": true, "b": true}
	a, _ := c.reserve("a", "claim", both, capacityWait{})
	wait := capacityWait{"waiting", now.Add(time.Minute)}
	refused := func() {
		if _, ok := c.reserve("mixed", "other", both, wait); ok {
			t.Fatal("overbooked")
		}
	}
	refused()
	c.toolLane(1)
	v := c.observe(now)
	if v.Profiles["a"].BlockedRunID != "waiting" || v.Profiles["b"].BlockedRunID != "" || v.Profiles["b"].Occupied != 1 || v.ToolLanes != 1 {
		t.Fatal(v)
	}
	s.Cancel("waiting")
	if c.observe(now).Profiles["a"].BlockedRunID != "" {
		t.Fatal("cancel")
	}
	refused()
	if c.observe(wait.until).Profiles["a"].BlockedRunID != "" {
		t.Fatal("expiry")
	}
	refused()
	c.release(a)
	if c.observe(now).Profiles["a"].BlockedRunID != "" {
		t.Fatal("release")
	}
	for i := range 3 {
		if _, ok := c.reserve(fmt.Sprint(i), "new", profileSet{"b": true}, capacityWait{}); !ok {
			t.Fatal(i)
		}
	}
	applyProfileLimits(t, c, 2, settingsstore.ModelLimits{"a": 1, "b": 2})
	v = c.observe(now)
	if v.Profiles["b"].Occupied != 3 || v.Revision != "2" {
		t.Fatal(v)
	}
	refused()
	applyProfileLimits(t, c, 3, settingsstore.ModelLimits{"a": 1, "b": 3})
	if c.observe(now).Profiles["b"].BlockedRunID != "" {
		t.Fatal("revision")
	}
	c.stop()
	if c.observe(now) != nil {
		t.Fatal("stale sample")
	}
}

// Only the alias-to-profile mapping changes between these two valid selections.
func TestModelCapacityPlannerCompactor(t *testing.T) {
	for _, strategy := range []string{"streamline", "router"} {
		for _, mode := range []string{"shared", "distinct"} {
			t.Run(strategy+"/"+mode, func(t *testing.T) {
				h := newSchedulerHarness(t)
				ctx := memoryFixtureClaim(t.Context(), h)
				configureSummaryWorkflow(t, &h.workflow)
				stage := h.workflow.Stages[h.workflow.EntryStage]
				stage.Planner = resolved.PlannerRef{PlannerID: strategy, Version: "1"}
				stage.ExecutionConfig = stage.On.Summarized.Escalate.ExecutionConfig.Effective
				stage.On.Summarized = nil
				if strategy == "router" {
					worker := stage.Agents["builder"]
					worker.Namespace = "second"
					stage.Agents["second"] = worker
					stage.ExecutionConfig.Agents["second"] = stage.ExecutionConfig.Agents["builder"]
				}
				stage.PlannerContextManagement = &resolved.PlannerContextManagement{
					Strategy:           resolved.PlannerContextCompact,
					Instructions:       contracts.ResolvedInstructions{Ref: "instructions/compact.md", Digest: "sha256:" + strings.Repeat("a", 64), Text: "Preserve decisions and evidence."},
					ContextWindowRatio: 0.75, KeepRecentGroups: 4, MaxCompactions: 8,
				}
				p := stage.ExecutionConfig.Planner
				p.ModelPolicy.ContextWindowTokens = 131072
				compactor := p.ModelPolicy.Clone()
				compactor.Ref.PolicyID = "custom-compact"
				compactor.Model = "custom-compact"
				compactor.MaxModelCalls, compactor.MaxWorkerCalls, compactor.MaxToolCalls = 1, 0, 0
				compactor.MaxTotalTokens = 140000
				p.CompactorModelPolicy = &compactor
				p.Origins.CompactorModelPolicy = "workflow.executionConfig.planner"
				if err := resolved.ValidateStageExecutionConfig(h.workflow.EntryStage, stage); err != nil {
					t.Fatalf("fixture config invalid: %v", err)
				}
				h.workflow.Stages[h.workflow.EntryStage] = stage
				workflow := executableWorkflow{workflow: h.workflow, stage: stage, stageName: h.workflow.EntryStage}
				execution := h.persistedExecution(t, runstore.StagePreparing)
				h.store.stages = []runstore.StageExecution{execution}
				aliases := map[string]string{}
				stage.ExecutionConfig.VisitModelRoutes(func(alias, _ string) { aliases[alias] = "a" })
				if mode == "distinct" {
					aliases[compactor.Model] = "b"
				}
				limits := settingsstore.ModelLimits{"a": 1, "b": 1}
				h.scheduler.options.Inventory = settingsstore.ModelInventory{Digest: "sha256:" + strings.Repeat("a", 64), Defaults: limits, Aliases: aliases}
				applyProfileLimits(t, &h.scheduler.capacity, 1, limits)
				if err := h.scheduler.prepareAndPlan(ctx, h.store.run, workflow, execution); err != nil {
					t.Fatal(err)
				}
				if h.planners.runCalls != 1 {
					t.Errorf("valid Stage refused before Planner, termination=%+v", h.store.stages[0].Termination)
				}
			})
		}
	}
}

func TestModelCapacityConfirmsActualWorkerProfiles(t *testing.T) {
	h := newSchedulerHarness(t)
	ctx := memoryFixtureClaim(t.Context(), h)
	runID := h.store.run.RunID
	claim, err := claimIDForRun(ctx, runID)
	if err != nil {
		t.Fatal(err)
	}
	batch := schedulerTestReservations(t, h.workflow.Stages[h.workflow.EntryStage])
	cfg := batch[0].ResolvedRuntimeConfig
	source := contracts.ResolvedModelPolicy{Model: "inherited"}
	cfg.CompactorModelPolicy = &contracts.ResolvedModelPolicy{Model: "budget", ModelSource: &source}
	limits := settingsstore.ModelLimits{"a": 1, "b": 1}
	h.scheduler.options.Inventory = settingsstore.ModelInventory{Aliases: map[string]string{cfg.ModelPolicy.Model: "a", source.Model: "b"}}
	applyProfileLimits(t, &h.scheduler.capacity, 1, limits)
	grant, ok := h.scheduler.capacity.reserve("stage", claim, profileSet{"a": true, "b": true}, capacityWait{})
	if !ok {
		t.Fatal("expected mixed grant")
	}
	defer h.scheduler.capacity.release(grant)
	if !h.scheduler.confirmCapacity(ctx, runID, "stage", nil, batch) {
		t.Fatal("inherited inference profile rejected")
	}
	cfg.CompactorModelPolicy = nil
	if h.scheduler.confirmCapacity(ctx, runID, "stage", nil, batch) {
		t.Fatal("accepted a different candidate profile set")
	}
}
