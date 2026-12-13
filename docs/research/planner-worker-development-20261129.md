# Planner/Worker comparison: development gate, 2026-11-29

The requested queued study started on the existing demo with debug. Its two
separate development Runs did **not** establish the required continuation paths.
The held-out matrix of four cases × five repeats × two arms remains queued:
40 intended, zero registered or submitted, no executable native plan created.
There is no comparative quality or cost verdict from this pair.

| Development arm | Observed outcome | Continuation evidence |
| --- | --- | --- |
| Streamline from admission + terminal Worker summary | Operator cancelled; released | No completed durable plan transition or returned Worker summary observed. No delivered model/Worker spans. Summary followed by remaining-work dispatch is unproven. |
| Passthrough + native Worker compaction | Succeeded; required JSON passes all six schema/domain/observation checks; released | One applied checkpoint, generation1, but both artifact writes preceded the compactor. No successful tool afterward. Later main response and finalization are observed; useful work after checkpoint is unproven. |

This is development, not an A/B estimate. Cancellation is an attributed operator
decision after the gate was not demonstrated, not an exhausted Stage deadline,
provider timeout or measured model quality failure. Both initial outcomes stay
in the development denominator; no favorable replacement has been submitted.

## Source, model and operational closure

Server and four Runtime processes use `f82dbdffc2a921690642a3e8c1b51c3084236a63`,
the release already verified for current R11/Facts. The primary checkout belongs
to a concurrent review lane and was not changed. Six task-owned immutable `@1`
Workflow/template/policy identities were appended to the existing operator
catalog; all285 previous identities were preserved. No new stand or schema
migration was created. Configured GLM5.3Flash role aliases, sampling and context
window were verified against actual configured role policies.

Both development arms receive identical source bytes with a distinct
`development_service.py`, Worker instructions and tool capabilities. Private
expectations remain evaluator-only. Ratio0.016, Stage3600seconds per attempt,
physical Worker request900seconds, repair/retry off, `facts-ab-debug` selects
`facts-ab-demo-debug-20261128@1`. The planned matrix concurrency is8 with
admission8 and16eligible allocation slots; development uses only two Runs.

Preparation arrived under task IDs already owned by main. The final distinct
identities are V507-001/V507-002; historical development intent and idempotency
keys retain their V506 prefix. This rename creates no new sample and changes no
published configuration bytes. The original intent retains its exact preparation
lock. Later unpublished source-lock refreshes cover integration and the actual
readiness consumer; a main-matrix freeze has not happened.

## Runtime observation and cleanup

For Streamline, durable Planner metadata retained `started` and
`request_recorded`, with no completed plan transition. This does **not** prove
that no Gateway/provider request was sent. The exact initiating waiting owner
remains unproven; there is no basis to call this an inference timeout or to change
the model.

Ordinary cancellation produced a bounded, correlated pre-fence snapshot:

```text
planner.runtime.abort
  → planner.runtime.finalize
  → core.async_tasks.join_owned_task
  → asyncio.tasks.wait
  → asyncio.tasks._wait
```

The task had cancellationCount2; its join remained pending at the stop deadline.
The Runtime recorded `runtime_exit_70`, and systemd confirmed ExecMainStatus70.
Fencing was retained. The original cloudru2 service was started on the same
source after both Runs released. Final health: four idle Runtime owners,
16slots, zero allocations, queue open and configured models unchanged. This
observed cleanup path does not, by itself, identify the original stalled task.

## Cost and coverage

Passthrough reports USD0.0108627936 with complete reported price coverage,
6calls: main4, compaction1, finalization1. One Worker's non-overlapping direct
phase token views contain57581 +26439 +1508 =85528 known tokens. Development
uses ordinary Runs, so no Managed Eval `member.usage` exists here; these phase
views are not added to another aggregate. Seventeen unique spans were delivered.
The compactor role alias and native generation identify the checkpoint;
`model.phase` was absent in those span attributes and was not invented.

Streamline Run cost is **unavailable**: amount null, unknownReports1 and no
activity rows. Reported calls0 is not evidence of zero actual inference.
The pair's known USD0.0108627936 is a lower bound. Cache and external evaluator/
preparation costs are unavailable. No complete paired-cost claim is made.

The Passthrough model saved a ledger as `builder/ledger`, while the optional
Workflow continuation slot is `builder/progress`. Required output remains
correct, but automatic reuse through the declared progress binding is unproven.
The literal JSON/source input can be completed before compaction, which is why
its useful result does not demonstrate recovery after compaction.

## Next prerequisite and verification

V507-003 records the smaller prerequisite: a genuinely multi-step disjoint
fixture with supported work remaining after context reduction, together with
resolution of the ordinary Planner waiting boundary. Any production Runtime
change needs its own established defect and tests. The simpler alternative is
to retain this pair as overhead/execution observations and keep40queued.
The activation gate is not silently relaxed.

All11 offline regressions and the complete Go catalog package pass. `make lint`
passes. Its first attempt lacked corepack in the runner PATH; the retained failure
was corrected by selecting the repository's pinned Node24/corepack, with no
source change. GET-only actual-demo readiness now resolves Audit executions
through task/attempt owners and follows public `page.nextCursor`; its regressions
cover those real shapes and cursor cycles. All60 prior prerequisite results were
current, scored and released before publication/development. Current R11/Facts
were already finished and released, and their selections were not changed.

Exact IDs, pins, artifact digest, phase observations, costs and safe fence
records are in `tasks/evidence/v507-002-development-demo-20261129.json`.
No origin push was performed. The original current-study analysis and HTML had
already been delivered to local main through `cff048cce`.
