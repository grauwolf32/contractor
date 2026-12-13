# Minimal follow-ups to the Planner/Worker comparison — 2026-11-30

Tasks V516-001–004 implement the bounded changes proposed after the historical40-member study. This is implementation evidence, not a new quality result. The original5/20 versus13/20 outcomes remain confounded and all20native pins-unverified pairs remain inconclusive.

## What changed

- **Artifact reads:** the current grant reads visible artifacts across the current Run. A Worker's single write namespace is not a read restriction. The model-visible namespace argument stays; the description now names its own output namespace, uses exact supplied refs and cursor-only continuation, and provides actionable missing/not-found errors. No speculative single-namespace grant/wire/default is added. Matching cursor+selectors remain valid, and unavailable exact versions never fall forward.
- **Existing recovery and prompts:** new unpublished Workflow/Template@4 candidates enable document@1 in both arms. One existing length/empty recovery stays within the invocation's original budgets. A regression proves a recovered tool operation and checkpoint, then refusal of a second length response:6calls/925known tokens including the compactor. Compact progress instructions preserve exact refs, covered scope, remaining work and scoped negative evidence; they avoid probing nonexistent ledgers or repeating completed work. No model/default, output-token limit or backend retry change.
- **Comparison:** future native comparisons require observable source/tasks pins. The consumer also verifies the accepted shared scorer ID/digest/required flag exactly, rejecting missing/extra/substituted checks or parameters. Portable scorer equality remains required. Historical verdicts are untouched.
- **Demo routes:** two existing SSH routes now use launchd KeepAlive with a10s restart throttle and private stderr. A deliberate stop of cloudru1's owned process was followed by a new PID and successful callback TLS/Gateway/collector HTTP checks. All16slots were free,0allocations and0newmodelcalls. Before each new admission batch, bounded health and config-pin checks run; a route failure stops new submissions while admitted work still collects/releases. The regression preserves12settled plus28unsubmitted of40.

## Validation

`make test-runtime`: **6939passed,136skipped**; the626-case compaction gate passed. Skips are explicit Linux/Podman capabilities, four live-model cases and the opt-in Interactsh server. `make lint` passed after integrating local main14ea0b39a. The full Go comparison package passed; PostgreSQL coverage is not claimed. All37offline comparison tests and54hybrid deployment tests passed. Full command/log hashes and skip reasons are in the [evidence](../../tasks/evidence/v516-minimal-fixes-20261130.json).

The first Runtime run used an unsupported system ffuf. Selecting the already installed demo ffuf2.3.0 corrected that environment; both focused and full reruns passed. One initial gRPC timeout did not recur in either rerun; its cause is not established. No unrelated transport fix was made.

## Pins and deployment limits

Candidate: `planner-worker-comparison-20261130-v6`, scorer`planner-worker-domain@6`, source-lock pin`sha256:24736a2ca3535c55f43510eeaeb295b868e6c560ced3b0b086fdeacb7423b33b`. The40-member matrix,175k boundary, configured models and12concurrency are unchanged. All old catalog bytes and the executed v5 protocol/lock are retained. New candidates are **not published or executed**; a fresh development pair and actual debug delivery are still required before another series.

The existing demo backend remains release`i1-m1-r2-676a42db2bc4`; only route supervision was applied. The Runtime read guidance is implemented in source, not deployed in that old backend. No migration, new stand or business-data replacement occurred. Route probes establish reachability, not full trace delivery. Early rejected empty diagnostic POSTs are retained as receiver events, not misreported as Run failures.

Private launchd plists cover the current controller GUI session. After logout/reboot the operator bootstraps them again; absent supervision fails the next admission gate. Revisit automatic startup under the stand's broader lifecycle contract, not through an Eval watchdog. No origin push was performed. Local main contains the accepted implementation. HTML R18 and the preserved primary checkout are recorded in the [delivery receipt](../../tasks/evidence/v516-delivery-20261130.json).
