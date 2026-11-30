# R21: comparison after finish, cursor and JSON feedback corrections

Finalized 2026-11-30 before the user-requested fixed-demo restart: **37 collected
and selected, three unsubmitted, all 40 expected outcomes retained**. Native
state is finished/current and conclusion remains inconclusive. All executed
Runs released. The last accepted Streamline Run was cancelled through the
ordinary API for the requested deployment; it is retained as cancelled, with
known partial costs. No replacement was made in this experiment.

| Final measure | Streamline + summary | Passthrough + compaction |
| --- | --- | --- |
| End-to-end quality / 20 | 9 | 10 |
| Execution | 12 succeeded, 6 failed, 1 cancelled, 1 unsubmitted | 15 succeeded, 3 failed, 2 unsubmitted |
| Known tokens | 28,640,237 | 23,209,893 |
| Known USD, lower bound | 2.0646869754 | 2.0642254338 |
| Debug complete / 20 | 17 | 17 |
| Useful context-reduction continuation observed | 6 | 9 |

Total known formal cost is **USD 4.1289124092** and **51,850,130 tokens**;
both full-arm totals are partial. Development USD 0.6664832792 stays separate.
Cache remains unavailable; phase views are not additional usage. The native
paired conclusion is inconclusive; a five-per-case descriptive bootstrap for
Passthrough minus Streamline quality is +5 percentage points, interval
[-20, +30] points. Infrastructure failures and incomplete execution prevent a
claim of a quality improvement. Exact frozen outcomes are in
[final evidence](../../tasks/evidence/v521-002-final-20261130.json).

Terminal failure classification: three `planner_session_unavailable`, four
`planner_plan_persistence_failed`, one `worker_budget_exhausted` (total tokens),
one `worker_gateway_unavailable`, and the explicit deployment cancellation.
The four plan-persistence failures are not automatically attributed to the
start-time deadlock without correlated causal evidence.

The following observations describe earlier snapshots and the original launch.

Follow-up during V522-001: the immutable route gate stopped admission at37/40;
35outcomes were collected and two accepted members still draining in the
[retained snapshot](../../tasks/evidence/v521-002-deadlock-followup-20261130.json).
The three unsubmitted members remain in the denominator. Both deadlock classes
have a [verified local fix](planner-eval-deadlock-20261130.md), merged into
local main at `c404ebbbe1969a2251b82b5ed6c5528a8aec6c6d`; it is not deployed
over this running comparison. No replacement or origin push. The launch
record below remains historical, not the current counters.

Status at launch, 2026-11-30: development finished; the formal comparison is
running on the existing demo. This is not a final quality result. V521-002 stays
in progress. Nothing was pushed to origin.

The Server and four Runtime processes use
`ab9adb3459e8da2a719e667edef7cb0fd4e59d7d`. Operator changes increase the joined
SSH health-probe budget from 10 to 30 seconds and derive native registration
keys from protocol identity. They do not change inference, Runtime timeout,
models or the deployed binary. No new stand, database migration or data reset
was performed.

## Frozen comparison

- Native experiment: `experiment-680e8d471840842bd9e9d1ad2fb72956`.
- Protocol/scorer v8, Workflow/Template @6; 40 members, 20 pairs, concurrency12.
- Four unchanged cases, five repetitions, seed503001; case and scoring bytes
  match R20. Historical selections and results remain unchanged.
- Both context thresholds:175000 tokens; each Stage attempt:3600 seconds.
- Configured GLM-5.3-flash preserved. Output limits: Planner/summarizer24576,
  Worker/finalizer32768, compactor56000.
- Debug enabled. Actual release, models, SDK, configs, source lock and route
  pins are retained in the private manifest and safe freeze.
- Safe freeze was committed as
  `f9d1b63eb698a70cfbf15fbf96417f48ce6b13ab` before the first formal submission.

## Disjoint development pair

Both original Runs succeeded, published exact schema-valid JSON, delivered
required Planner/Worker debug evidence, settled native cost and released. No
replacement was used. Full tool observation coverage and zero trace gaps were
observed. These are development expenses, separate from formal quality.

| Measure | Streamline + summary | Passthrough + compaction |
| --- | --- | --- |
| Run | `run_9a8cbe53af0941ce664d6890126c5554` | `run_1e5dba608129ba29529c2d9136cc834c` |
| Quality |14/15 checks; architecture fails |15/15 checks pass |
| Useful continuation |3 summaries,4 Worker dispatches |2 committed checkpoints |
| Known total tokens |6,320,122 |4,613,345 |
| Logical model calls |64 |42 |
| Native cost call observations |67 |47 |
| Native USD |0.3836559752 |0.282827304 |
| Tool failures |61 |15 |

Native cost coverage is complete and its basis is **mixed**, combining provider
and Gateway pricing. Do not describe the total as wholly provider-reported.
Logical model calls and physical cost observations have different units and
need not be equal after transport recovery. Phase views must not be added to
aggregate totals again. The separately reported summarizer is added once to
direct Stage metrics. Cache counters remain unavailable. Combined known
development usage is10,933,467 tokens and USD0.6664832792.

Streamline included both requested service edges but added the actual
`caller -> gateway` actor edge to all32flows. The public objective requests
the two service edges; the unchanged scorer requires that exact set. This is
an output-selection failure, not evidence of an incorrect vulnerability
judgment. All source judgment, provenance, API, negative-evidence and inventory
checks passed.

Trace evidence shows repeated `read_artifact` calls supplying explicit
non-null window arguments conflicting with their cursor. The error and
correction guidance reached model tool responses. Runtime argument defaults
are nullable, so these observations do not establish default injection by the
tool. No instructions or scorer were changed during either development Run.

## Incidents and limits

During development, Gateway OpenRouter requests returned disconnect errors.
Native recovery resumed the original invocations. Cloudru2 temporarily lost
heartbeat visibility and later returned without service restart. The user
confirmed network lag. No manual Gateway retry was sent.

The formal consumer initially received HTTP503 while submitting its twelfth
member. Its retained admission and idempotency key were reconciled by resuming
the same consumer manifest. No new experiment or replacement member was
created. Three formal Runs failed before model calls with
`planner_session_unavailable` during preparation. Server logs separately record
SQLSTATE40001 serialization conflicts and SQLSTATE40P01 deadlocks. These facts
identify a storage/concurrency failure class, not its precise lock owner; they
must not be attributed solely to the user's network lag.

The launch snapshot retains17accepted,5collected and23not yet submitted. Those
three failed outcomes remain within the original40. The ordinary consumer is
responsible for collecting debug, exact outputs, native usage/cost, explicit
selections and finalization. Route failure stops further admission; the
denominator still includes unsubmitted members. Do not replace unfavorable
outcomes or change frozen settings while the series is running.

Historical R20 comparison is descriptive: production feedback and instructions
changed together, and network/storage incidents differ. A single development
pair supports the execution gate, not a model or production-default promotion.

## Evidence and verification

- [Preparation](../../tasks/evidence/v521-002-preparation-20261130.json).
- [Development](../../tasks/evidence/v521-002-development-20261130.json).
- [Native safe freeze](../../tasks/evidence/v521-002-native-freeze-20261130.json).
- [Dispatch snapshot](../../tasks/evidence/v521-002-dispatch-start-20261130.json).
- [Route fix](../../tasks/evidence/v521-001-route-health-20261130.json).

Full deployment helper tests:56passed. Full offline comparison package:
37passed. `make lint` passed after the final operator/identity changes. No
database test was run or counted as passing for these operator-only changes.
The external HTML report retains prior evidence copies and adds R21. Its
1440/760/390px checks passed without overflow, missing links, external requests
or page errors. Private continuation and logs are under
`.local/eval-v521-20261130/`; the tracked task remains open until the formal
outcomes and final report are settled.
