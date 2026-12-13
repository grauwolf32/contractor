# Planner preparation and Eval projection deadlocks

V522-001 investigates the PostgreSQL failures in R21. The existing demo remains
on `ab9adb3459e8da2a719e667edef7cb0fd4e59d7d`; the fix is developed separately.
The running experiment is not redeployed, restarted or rescored by this change.

## Evidence

The PostgreSQL journal at2026-11-30 19:03:13–19:03:24 MSK contains explicit
deadlock graphs, not just the public `planner_session_unavailable` wrapper:

1. A Planner start changes its Stage to running. The Stage's Eval-dirty trigger
   locks `eval_projection_queue`. The same transaction then registers expected
   cost and waits for `projects FOR UPDATE`. Eval admission/collection already
   holds that Project `FOR SHARE` and waits for the queue. Graphs at19:03:14.385,
   19:03:17.547 and19:03:19.549 identify these statements.
2. A Run's dirty trigger holds the queue and waits for the experiment's foreign
   key `KEY SHARE`. The Eval owner holds the experiment `FOR UPDATE` and needs
   the queue. Graphs at19:03:22.577 and19:03:23.594 name that FK check.

The three initial R21 failures rolled back Planner preparation before model
calls. Their public outcomes and known costs remain unchanged. Network recovery
was a separate development incident and does not explain these database cycles.

The same cost-order defect applies to Audit children: updating the retained
Audit execution cost fires an Eval-dirty trigger before the old composition
reaches Project cost. Worker admission and received Worker/Planner reports use
that common composition too.

## Minimal correction

- Register the expected Planner cost before the Stage start in the same existing
  transaction. Both roll back if the ordinary start rejects its state or input.
- Apply Project cost before Audit cost/execution updates, through the same owning
  stores, preserving one atomic participant/Run/Audit/Project replacement.
- Use `FOR NO KEY UPDATE` for the shared experiment mutation mutex. Experiment
  identity is immutable; the mutex still excludes other mutations and deletion
  but permits the foreign-key read. Project deletion fences stay `FOR SHARE`.

There is no new table, migration, lock manager, receipt or retry loop. Run-first
locking, queue-before-member order, mutation CAS, claim fencing and inference
budgets retain their existing owners. Increasing retries or weakening the
Project deletion fence would leave the observed cycle or break another contract.

## Regression boundaries

Real PostgreSQL tests use an ordinary bound Eval Run and the production
`Participants.StartPlanner`. A Project fence is held while that start reaches
its Project cost lock; another transaction must still be able to acquire the
Eval queue immediately. The old code fails this check. Successful completion
then proves one Planner session, one started event and one expected cost slot.

The second test runs a real Run transition through the dirty trigger's initial
queue INSERT branch while the production experiment mutex is held. The old
mutex blocks its FK; the corrected mutex permits it. The ordinary existing-row
UPSERT did not reproduce this FK wait in the isolated fixture: do not claim
every dirty UPSERT takes that FK lock. The native journal proves the FK wait in
the incident, while the test covers the lock compatibility that removes it.

Four Audit-child cases cover Planner start, Worker admission, Planner report
and Worker report. Each waits behind a Project fence without already owning
the Audit row. All four fail on the old composition. Existing replay, missing
coverage, parent-write rollback, retention and deletion checks remain. A rejected
Planner start additionally proves that its earlier expected cost write rolls back.

Tests observe PostgreSQL lock ownership and use NOWAIT to assert compatibility;
context deadlines only guard hangs. No latency threshold establishes correctness.
Fixtures and deterministic checks use one owned disposable database, never the
demo business database.

## Current Eval

At the retained route-stop snapshot,37of40members were admitted and29collected.
The immutable route gate stopped new admissions with `route_unavailable`; the
remaining accepted work continues draining. Three unsubmitted members stay in
the full denominator. No replacement experiment, Run or result was introduced.
The safe operational record is maintained alongside
[R21 evidence](planner-worker-feedback-r21-20261130.md), with exact private
continuation under `.local/eval-v521-20261130/`.

Verification results and local integration are recorded in the task evidence;
this report does not claim that the running demo already contains the fix.
