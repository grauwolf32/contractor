# R22: comparison after deploying the Planner PostgreSQL deadlock fix

The user requested deployment and a fresh Eval on 2026-11-30 after confirming
that R21 had run before the fix. The existing demo now runs the Server built
from local main `50d20f8d7bbe10649719b2b9e75ffcc806142e7b`, containing
V522-001 (`53fa1e249e41e02508c791971168319fa7e3a08b`). No origin push.

Only Server production code differs from the preceding deployment. Runtime,
UI, API, catalog and migration source trees have no diff; their existing
processes and immutable identities are retained. Runtime/UI source pin remains
`ab9adb3459e8da2a719e667edef7cb0fd4e59d7d`, with byte-equivalent source at the
new main. The migration ledger remains 1–5; no migration or data reset was
performed. All business counts, model settings, debug binding and catalog
lock remained equal across deployment. Four existing Runtime owners provide
16 slots. The maintenance queue was restored to its original open state.

Deployment revealed a separate stale cloudru1 SSH forwarding session. The
existing supervised replacement failed to bind remote ports 8443, 4000 and
16006. The original remote sshd PID 298552 had no child processes and owned
exactly those three loopback listeners; PID/start identity and listener set
were rechecked before SIGTERM. The unchanged supervised route reconnected.
The ordinary bounded route gate passed twice; endpoint bounds, transport argv,
models and Runtime settings were not changed. No additional stand was created.

[Deployment evidence](../../tasks/evidence/v522-002-demo-deployment-20261130.json)
and [offline preparation evidence](../../tasks/evidence/v522-002-preparation-20261130.json)
record the actual build, preservation and verification. V522-001 already passed
942 PostgreSQL/race tests with five declared skips and a final 101-test runservice
suite, plus lint. This new protocol also passed its full offline package and lint.

## Preserved prior experiment

R21 is finished/current: 37 selected and released, three unsubmitted, denominator
40. Quality is 9/20 Streamline versus 10/20 Passthrough, native inconclusive.
The final Streamline Run was cancelled through the ordinary API for this
explicit user-requested deployment. It remains a cancelled, partial-cost
outcome. All historical selections, outputs and known costs are retained;
there is no replacement in R21. See the [final R21 report](planner-worker-feedback-r21-20261130.md).

## New immutable execution

Protocol `planner-worker-comparison-20261130-v9` and scorer identity
`planner-worker-domain@9` distinguish the new metadata and source closure.
Executed v8 protocol/lock are archived without edits. Scorer logic, case bytes,
instructions, models and Workflow/Template @6 are unchanged. Four fixed cases,
five repetitions and two arms give 40 expected members with seed503001 and
concurrency12; existing16slots queue excess demand ordinarily.

Both context thresholds remain175000, Stage allowance3600seconds, member
observation75minutes. Output budgets remain Planner/summarizer24576,
Worker/finalizer32768 and compactor56000. There is no new repair stage, backend,
model selection, timeout bypass or favorable replacement sample.

Before formal admission, the original separate development pair must prove
execution, required publication, Planner/Worker debug delivery, native cost
settlement and release. Content quality and actual summary/checkpoint activation
remain independently measured; unfavorable content does not cause a rerun.

- Streamline development: `run_fd9ce5415e7420625b49042bf739a94b`.
- Passthrough development: `run_eb6d88ed3d78635eb315ca599552e5c0`.
- Formal registration and dispatch: pending development proof at this snapshot.

The private operational journal is `.local/eval-v522-20261130/CONTINUE.json`.
The existing HTML report now preserves the final R21 denominator and a separate
R22 deployment/development section. Historical source copies are hash-verified;
1440/760/390px QA passed without overflow, missing links or page errors.
