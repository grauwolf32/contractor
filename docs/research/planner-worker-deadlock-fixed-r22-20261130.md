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

## Original Passthrough development failure

The original Passthrough development Run failed with
`worker_output_limit_exceeded`, released, and settled complete native cost:
USD0.1767103395, 19 model calls, 2,242,451 tokens, 26 tool calls and nine tool
failures. Trace coverage is complete with50spans and no gap; the ordinary
compaction checkpoint and useful continuation are proved.

Two Worker responses each consumed exactly32768output tokens and raised
`OutputTokenLimitExceeded`. The first was followed by further model/tool work
through the existing bounded response recovery; the second ended the Run.
This is not a PostgreSQL preparation deadlock or missing trace delivery. The
original outcome remains failed and is not replaced. Streamline continues.
The earlier successful-development execution gate is therefore unmet; the user
was asked whether to measure all40on unchanged settings retaining this failure
class, or address output-limit handling before formal admission. No formal
member has been submitted and no code/model/budget change was made.

[Retained output-limit evidence](../../tasks/evidence/v522-002-development-output-limit-20261130.json).

## Authorized admission decision

User2026-11-30 delegated the choice after the failed Passthrough pilot. Proceed
with all40members on unchanged settings: execution/publication failures are
measured outcomes, not reasons to replace pilots or alter budgets. Both original
pilots must still terminate, release, deliver matching Planner/Worker debug and
settle native accounting. Exact source/config/model pins and ordinary route
health/capacity checks remain mandatory. The pre-alignment v9 protocol/lock are
retained under history; no native v9 registration existed at the decision.

The initial successful-publication gate above is historical and superseded for
this successor. Models, instructions, fixtures, scorer logic and recovery policy
remain unchanged. The original Streamline continues; no favorable pilot rerun.

## Completed original development pair

Both original Runs are terminal, released and cost-settled with required debug
delivered and complete tool observation. Streamline succeeded and published
schema-valid JSON; content fails the frozen constraints and architecture checks,
while flow coverage, current versions, source judgment/provenance, API contract,
negative evidence and hypothesis boundaries pass. Three summaries and four
Worker dispatches prove useful continuation. Its complete native cost is
USD0.310913383 across57priced calls.

Passthrough remains failed/output-limit with one useful compaction checkpoint
and complete native costUSD0.1767103395 across19priced calls. Total development
cost isUSD0.4876237225, retained separately from the formal40. These unfavorable
outcomes are not replaced or used to tune the held-out case/scorer/configuration.
The revised gate measures success/publication and requires observability/release.

## Output-limit recovery audit

The original Passthrough pilot did use `responseRecovery: document@1`. Its first
explicit `length` response consumed32768output tokens; the next request returned
a usable tool call after17267output tokens. Six successful main-model responses
separate that first limit from the second explicit `length` response, again32768.
Both limited response projections contain reasoning only, without accepted text
or a complete tool call. These are observed provider finish reasons, not a
classification inferred only from matching the numeric cap.

WRK-R198 and LIM-WRK-38 allow one recovery across the whole logical Worker
invocation. Successful intervening turns and compaction do not renew it. The
second limit therefore exhausted the existing allowance; Workflow@6 selects
`on.failed.fail`, so there is no fresh Stage retry. The code supplies a fixed
shorter-answer continuation in the same session with the same response ceiling.
The live input trace is truncated at its bounded content limit; it cannot prove
whether that final continuation text reached the provider. Absence from that
preview is not a delivery failure. The observed additional request and subsequent
useful work do prove that the recovery path ran.

OpenRouter currently advertises131072completion tokens for this model. The user
questioned the proposed65536ceiling; no such change has been applied. Current
Worker/finalizer limits remain32768. Both original pilots and their complete
costs remain retained. Formal submission is still0/40; the capacity gate also
rejected admission after the network outage (two local owners idle, cloudru1
fenced, cloudru2 absent). No formal metadata was registered by that attempt.

[Safe recovery audit](../../tasks/evidence/v522-002-response-recovery-audit-20261130.json).
