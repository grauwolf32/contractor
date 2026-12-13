package scheduler

import (
	"bytes"
	"context"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// Exercise preparation through the actual admission, reservation and invocation
// boundaries. A Worker name and a namespace both collide with executor names.
func TestStagePlacementRoles(t *testing.T) {
	for _, strategy := range []string{"passthrough", "streamline", "router"} {
		t.Run(strategy, func(t *testing.T) {
			h := newSchedulerHarness(t)
			ctx := memoryFixtureClaim(t.Context(), h)
			stage := h.workflow.Stages[h.workflow.EntryStage]
			expected := 1
			if strategy != "passthrough" {
				configureSummaryWorkflow(t, &h.workflow)
				stage = h.workflow.Stages[h.workflow.EntryStage]
				stage.Planner = *stage.On.Summarized.Escalate.Planner
				stage.ExecutionConfig = stage.On.Summarized.Escalate.ExecutionConfig.Effective
				stage.On.Summarized = nil
				worker := stage.Agents["builder"]
				worker.Namespace = "planner_executor"
				stage.Agents["builder"] = worker
				expected++
				if strategy == "router" {
					stage.Planner = resolved.PlannerRef{PlannerID: "router", Version: "1"}
					worker.Namespace = "second"
					stage.Agents["planner_executor_1"] = worker
					stage.ExecutionConfig.Agents["planner_executor_1"] = stage.ExecutionConfig.Agents["builder"]
					expected++
				}
			}
			h.workflow.Stages[h.workflow.EntryStage] = stage
			workflow := executableWorkflow{workflow: h.workflow, stage: stage, stageName: h.workflow.EntryStage}
			execution := h.persistedExecution(t, runstore.StagePreparing)
			before := bytes.Clone(execution.StageSpecSnapshot)
			h.store.stages = []runstore.StageExecution{execution}
			if err := h.scheduler.prepareAndPlan(ctx, h.store.run, workflow, execution); err != nil {
				t.Fatal(err)
			}
			invocation := h.planners.invocation
			if h.allocator.reserveCalls != 1 || h.workers.prepareCalls != 1 || len(h.workers.preparedReservations[0]) != expected || h.planners.runCalls != 1 {
				t.Fatalf("Stage did not use one complete placement: reserves=%d prepares=%d invocations=%d", h.allocator.reserveCalls, h.workers.prepareCalls, h.planners.runCalls)
			}
			if len(invocation.Workers) != len(stage.Agents) || (invocation.RuntimeExecutor != nil) != (strategy != "passthrough") {
				t.Fatal("incorrect executor or roster size")
			}
			for _, r := range h.workers.preparedReservations[0] {
				if r.AgentTemplate.Runtime.IsPlanner() {
					if r.Workspace != nil || invocation.RuntimeExecutor.AllocationID != r.Grant.AllocationID {
						t.Fatal("incorrect executor binding")
					}
				} else if handle := invocation.Workers[r.Grant.LogicalAgentName]; handle.AllocationID != r.Grant.AllocationID || handle.WorkerRuntimeRef.IsPlanner() {
					t.Fatal("worker missing or substituted")
				}
			}
			after, err := stageSnapshot(workflow.stage)
			if err != nil || !bytes.Equal(before, after) || !bytes.Equal(before, h.store.stages[0].StageSpecSnapshot) {
				t.Fatal("pinned stage changed")
			}
		})
	}
}

type invalidPreparedWorkers struct {
	*memoryWorkers
	missing bool
}

func (w invalidPreparedWorkers) PrepareAll(ctx context.Context, reservations []controlplane.Reservation, settings map[string]runtimesettings.WorkerExecutionSettings) (map[string]contracts.WorkerHandle, error) {
	handles, err := w.memoryWorkers.PrepareAll(ctx, reservations, settings)
	if w.missing {
		delete(handles, "builder")
	} else {
		h := handles["builder"]
		h.AllocationID = "superseded"
		handles["builder"] = h
	}
	return handles, err
}

func TestIncompletePreparedRosterReleasesEntireBatch(t *testing.T) {
	for _, missing := range []bool{true, false} {
		h := newSchedulerHarness(t)
		configureSummaryWorkflow(t, &h.workflow)
		stage := h.workflow.Stages[h.workflow.EntryStage]
		stage.Planner = *stage.On.Summarized.Escalate.Planner
		stage.ExecutionConfig = stage.On.Summarized.Escalate.ExecutionConfig.Effective
		stage.On.Summarized = nil
		h.workflow.Stages[h.workflow.EntryStage] = stage
		workflow := executableWorkflow{workflow: h.workflow, stage: stage, stageName: h.workflow.EntryStage}
		execution := h.persistedExecution(t, runstore.StagePreparing)
		h.store.stages = []runstore.StageExecution{execution}
		h.scheduler.workers = invalidPreparedWorkers{h.workers, missing}
		if err := h.scheduler.prepareAndPlan(memoryFixtureClaim(t.Context(), h), h.store.run, workflow, execution); err != nil {
			t.Fatal(err)
		}
		if h.planners.createCalls != 0 || len(h.allocator.grants) != 0 || h.workers.abortCalls != 1 || h.workers.releaseCalls != 1 || h.workers.releasedBatches[0] != 2 || h.store.stages[0].State != runstore.StageInterrupted {
			t.Fatalf("invalid roster escaped cleanup: missing=%v events=%v", missing, h.events.values)
		}
	}
}
