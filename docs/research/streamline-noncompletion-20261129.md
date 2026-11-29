# Streamline noncompletion: reproduced, fixed and checked on demo

2026-11-29. User clarification: compaction was not required at this input volume. Its nonactivation is not a defect; the forced-activation proposal V507-003 is archived. This follow-up investigates ordinary Streamline completion, preserving the earlier two development outcomes. There is no new40-member comparison result.

## What failed and what changed

1. **Schema-valid finish rejected.** Local Run `run_b2cb8d310035a60fd10a381effefec64` produced the Worker result, then Planner selected `finish(error:null)`. The advertised schema allowed this, while the shared Streamline/Router typed decoder rejected it with `planner_operation_invalid`. The fix annotates that exact nullable field; malformed, duplicate, unknown and nonnullable inputs stay rejected. Real schema/typed, PostgreSQL and process regressions cover explicit null.
2. **Cloud model route unavailable.** The pinned `local-litellm@1` loopback endpoint was unavailable on both cloud owners. Restoring return routes to the same Gateway allowed `run_d8e99ffe3f4f18e4372faeb989d96216` to recover from `gateway_unavailable` and complete within its existing Stage. Models, sampling and immutable Workflow identities did not change.
3. **Cloud2 private RPC route unavailable.** The old advertised private origin timed out from cloud2, although its CLI used a working loopback return. The demo now explicitly uses the same verified loopback private origin on every owner. This is an operator route correction, not an authorization or TLS fallback.
4. **Failed RPC retirement could hang forever.** Correlated cloud2 Run `run_203264d9a69fff111a6fce86c748650f` exposed `before_model → RPC release → TLSForwarder._close → asyncio.Server.wait_closed`, before a model request phase. Tasks were joined, but accepted clients could remain open when a forwarding coroutine never started or a bounded graceful close did not drain. The existing owner now closes accepted resources synchronously, aborts remaining owned transports and joins actual closure. Deadlines, receipt/replay owners, cancellation joins and code70 fencing remain intact.

The new journal binds trusted Planner Run/Stage/allocation/invocation identities and effective deadlines, separates host operations, and includes the joined child's bounded safe coroutine frames in the existing one-shot warning. It records no locals, arbitrary task names, credentials or request payload. The old R12 missing transport history is not reconstructed retrospectively; the same failure class was reproduced and localized in new diagnostic Runs.

## Fresh proof on the original cloud2 path

Run `run_18cfd68a54dd4dd75b69c20416fddbf5` used **Planner on cloudru2 + local Worker**, the same published `planner-worker-eval-streamline-summary@1`, configured GLM5.3Flash role models, original input revision and `facts-ab-debug`. It **succeeded, published the required result and fully released**. Four content checks pass: strict output schema, exact constraints, exact source finding and factual support. Two environment-oracle checks remain unscored; no empty oracle is invented.

Actual collector delivery contains **20 spans**, including3Planner and4Worker/finalizer model spans, the accepted finish and Worker dispatch. Correlated cloud2 journal shows completed host operations. Known input+output across these7 nonoverlapping observed model spans is **22762 tokens**; this is a diagnostic breakdown, not a Managed Eval member total. Native Run cost is **USD0.0020520893**,7calls/7priced, `coverage=complete`. Role costs and Worker phases are not added again. No summary or compaction activation is required on this short input.

A preceding successful final-source Run placed both allocations locally: a4-slot Runtime can host both. It is retained as a local control, not substituted for the cloud2 proof. For the exact cloud2 test only, local capacity was reduced to one slot at admission; all four owners and16slots are restored afterward. Two earlier constrained-placement requests never reached model admission and remain recorded as cancelled operational requests, not quality samples.

## All diagnostic outcomes and cost

| Request | Exact Run | Outcome | Reported USD / coverage |
| --- | --- | --- | --- |
| local | `run_b2cb8d310035a60fd10a381effefec64` | failed / released | 0.004642482 / complete |
| cloudru2 | `run_09e882545366f6e20254cbd857909d68` | cancelled / released | None / unavailable |
| cloud | `run_0fb6aa96466ccdcfd11291c7d9fc1678` | cancelled / released | None / unavailable |
| unrestricted | `run_2378e7f692508044d3a6106abd2dbb1c` | cancelled / released | None / unavailable |
| gateway-route-recovery | `run_d8e99ffe3f4f18e4372faeb989d96216` | succeeded / released | 0.00542642 / partial |
| cloud2-retirement-wait | `run_203264d9a69fff111a6fce86c748650f` | cancelled / released | None / unavailable |
| final-local-placement-control | `run_6ff79cc240e2a64166c0a4e638549cd0` | succeeded / released | 0.0045472535 / complete |
| final-cloud2-planner-proof | `run_18cfd68a54dd4dd75b69c20416fddbf5` | succeeded / released | 0.0020520893 / complete |

All8new diagnostic requests are retained and released. Known reported diagnostic spend is **USD0.0166682448**, a lower bound because unknown/unavailable prices remain unknown. Including the earlier R12 development pair's known USD0.0108627936, known development+diagnostic spend is **USD0.0275310384**, also a lower bound. The recovered cloud1 Run preserves18accounted calls,7priced and `partial`; failed transport observations are not assigned zero. Ordinary diagnostics have no `member.usage`. Missing cache and external evaluator/preparation measurements remain unavailable.

## Verification and deployed state

Combined latest-main source **31686ddc4ee94bcdab53098af40502e9f8ea1b3b** includes the concurrent V506 transport/timeout fixes and V508 immutable Fact-guidance successors. This fix's primary commits are nullable finish `8c9c204af`, diagnostic correlation `f2928708fa6624e77f5be8186c8a3c76847445f8`, and TLS retirement `e9fc7c2724eb77b8a94f130ef9354de7a6208f9b`.

- `make test-runtime`: **6907passed,136declared skips**;623selected compaction cases and both report verifiers passed. Optional/platform/live skips are not passing coverage.
- `make lint`: passed on the combined source.
- Real Server/Runtime/PostgreSQL `TestRoutingAndEscalationProductionBoundaries`: expected root and selected subcases passed; no zero-test selection.
- Full owning Go/PostgreSQL packages and four native TLS/RPC Runtime test modules passed. Unchanged production code failed the regressions.
- The initial full Runtime failure caused by private helper umask077 and wrong ffuf executable is retained; corrected test environment passed without weakening production behavior.

Same existing demo, no extra live stand: **4idle Runtime,16available slots,0allocations, queue open**, same configured model and admission8. Schema5/migrations unchanged, business data preserved. All294prior catalog identities are intact;51new immutable latest-main successors are available. Temporary profiler is off and scoped CLI logger DEBUG is removed; native debug remains enabled by `facts-ab-debug`. The owned disposable test database was dropped after its test processes stopped.

SSH transports disconnected during preparation before a final model Run was submitted. Existing-identity routes were reconnected and actual heartbeat/mTLS readiness rechecked. Replacement registration may wait the old confirmed lease, so final capacity is verified from fresh capacity4 registrations rather than stale idle rows. This work does not introduce a transport supervisor or claim network high availability.

## Remaining comparison

V507-004/005/006 fix ordinary completion and observability. V507-002 still owns the actual native consumer/freeze and40-member measurement. Models, four fixtures, two compositions, five repeats and concurrency8 remain the intended matrix; previous outcomes and pins stay exact. There is no A/B verdict or production promotion from these diagnostics. Code is merged locally; **origin push was not performed**.

Exact evidence: `tasks/evidence/v507-006-streamline-noncompletion-20261129.json`.
