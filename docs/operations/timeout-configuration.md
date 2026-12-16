# Operational timeout configuration

Server process settings belong to `ServerConfig.spec`, not AgentTemplates,
ModelPolicies, RuntimeLabels or AuditProfiles. The sample is
[`configs/server.local.yaml`](../../configs/server.local.yaml). Changes require a
process restart. The startup `effective operational settings` log includes only
resolved durations and the Audit claim batch; it excludes URLs, paths and secrets.

## Settings and ownership

| ServerConfig path | Default | Scope |
| --- | --- | --- |
| `shutdownTimeout` | `40s` | Each shutdown phase: public request drain, Scheduler drain, private API drain |
| `runtimeRequestTimeout` | `30s` | One private Runtime or A2A HTTP request |
| `workerRequestTimeout` | `180s` | One Worker invocation request; also bounds each Worker model request and sizes the Worker's model recovery probe lease |
| `plannerTimeout` | `30m` | Default Stage deadline from admission when Workflow stageTimeoutSeconds is omitted; also bounds each planner model request and sizes the planner's model recovery probe lease |
| `llmRecovery.initialDelay` | `1s` | First delay between model recovery probes |
| `llmRecovery.maxDelay` | `30s` | Largest delay between model recovery probes |
| `llmRecovery.automaticWindow` | `5m` | Initial backoff window before automatic checks continue once a minute while work is waiting |
| `scheduler.askHumanHold` | `5m` | Maximum time to keep the asking Worker allocation from question opening. Capped by the owner response deadline. Set `0s` for immediate release. Stored deadlines survive changes. |
| `scheduler.pollInterval` | `1s` | Delay between Scheduler lane refills and terminal release recovery passes; retry delay after a failed claim renewal |
| `scheduler.claimDuration` | `2m` | Run claim lease, renewed every third of it (LIM-SCH-15); at least 1us and at least twice `scheduler.operationTimeout` |
| `scheduler.leaseScanInterval` | `1s` | Delay between scans for lost Runtime allocations |
| `scheduler.operationTimeout` | `30s` | One Scheduler store operation: claim, renewal, read, transition, commit or release marker. Runtime batches use the `runtimeLifecycle` budgets. Also bounds one pass of the expired-telemetry cleanup, which runs in its own loop outside the Scheduler lanes |
| `scheduler.finalizationTimeout` | `10s` | Absolute finalization deadline recorded with the Stage candidate |
| `scheduler.abortTimeout` | `10s` | Absolute abort deadline recorded with the termination transition |
| `runtimeLifecycle.prepareTimeout` | `30s` | One Stage prepare batch, every allocation in order; a failed batch is cleaned up under `runtimeLifecycle.cleanupTimeout` |
| `runtimeLifecycle.cleanupTimeout` | `30s` | One release batch or failed-prepare cleanup, including abort then release |
| `projectLifecycle.operationTimeout` | `30s` | One Project deletion claim, release/defer, cancellation or drain step |
| `projectLifecycle.claimDuration` | `1m` | Project deletion claim lease; at least 1us and must exceed its operation timeout |
| `projectLifecycle.purgeTimeout` | `2m` | One Run purge or the final Project purge; a purge claim's lease grows by the amount this exceeds the operation timeout |
| `auditController.pollInterval` | `1s` | Delay between Audit claim attempts |
| `auditController.claimLease` | `30s` | Audit controller ownership lease, 1s..5m and at least twice its operation timeout |
| `auditController.operationTimeout` | `10s` | Claim, reconcile or release operation; includes work inside reconciliation |
| `auditController.claimBatch` | `8` | Concurrently claimed Audits, 1..100; separate from child Run batches in AuditProfile |
| `database.connectTimeout` | `5s` | Establish one PostgreSQL connection, including the Control Plane lease session ([PER-R27](../spec/platform/persistence.md)) |
| `database.acquireTimeout` | `2s` | Wait for a pooled connection |
| `database.queryTimeout` | `20s` | Client database operation budget, including each startup statement of the Control Plane lease session ([PER-R27](../spec/platform/persistence.md)) |
| `database.statementTimeout` | `15s` | PostgreSQL statement execution |
| `database.lockTimeout` | `2s` | PostgreSQL lock acquisition, including a new active Server's wait for its predecessor's lease-fenced writes, whose expiry stops startup ([PER-R35](../spec/platform/persistence.md)) |
| `database.idleTransactionTimeout` | `30s` | PostgreSQL idle transaction lifetime |
| `a2a.pollInterval` | `100ms` | Delay before the first poll of a non-terminal A2A task; every poll that finds it still running doubles the delay, up to 2s or this value when it is longer (LIM-PLN-7) |
| `credentialManagement.connectTimeout` | `3s` | LiteLLM virtual-key API connect/TLS timeout, at most 1m |
| `credentialManagement.requestTimeout` | `15s` | One LiteLLM virtual-key management request, at most 2m |

Use positive Go durations such as `250ms`, `10s` or `2m`.
The optional `scheduler.askHumanHold` also accepts zero. Use whole
microseconds for this setting. Override it with
`CONTRACTOR_SCHEDULER_ASK_HUMAN_HOLD` or `--scheduler-ask-human-hold`.
The owner wait consumes no active execution time. A2A requests end at
the question and resume after admission. Their timeouts need no increase.

Database operation budgets must be 1ms..24h and satisfy
`lockTimeout < statementTimeout < queryTimeout`. Duration overflow is rejected.
A larger inner timeout is permitted where an outer deadline already bounds it:
for example, an HTTP request with a 30s timeout inside 10s finalization still ends
by the 10s deadline. Credential management budgets do not control LLM inference.

For long analysis Workflows, publish a new immutable Workflow with
`spec.stageTimeoutSeconds: 3600`. This gives every admitted Stage attempt up to
60 minutes; omission keeps the process default of 30 minutes. Summary
continuation still applies its own shorter allowance. Leave physical Worker
request, cleanup and heartbeat settings independent. Set the outer Eval member
or Audit deadline high enough to cover all intended stages/retries and cleanup;
it can otherwise cancel earlier. This selection does not change Scheduler or
Eval concurrency and does not alter already pinned Runs.

## Input precedence and PostgreSQL

For each new grouped setting: defaults < YAML < environment < flags.
`spec.scheduler.finalizationTimeout` maps to
`CONTRACTOR_SCHEDULER_FINALIZATION_TIMEOUT` and
`--scheduler-finalization-timeout`. Other group/field names follow the same
conversion to uppercase underscores or lowercase hyphens; for example,
`a2a.pollInterval` maps to `CONTRACTOR_A2A_POLL_INTERVAL` and
`--a2a-poll-interval`. `auditController.claimBatch` follows this rule too.

The connection URL and credentials remain outside ServerConfig. The production
pool rejects `connect_timeout`, `statement_timeout`, `lock_timeout` and
`idle_in_transaction_session_timeout` in PostgreSQL connection settings,
including the relevant pgx environment inputs and `options` overrides. Move these
values into the `database` group instead of configuring the same timeout twice.
Connection-count, TLS and other unrelated DSN settings retain pgx semantics.
Maintenance and diagnostic pools retain their existing explicit policies.

## Deadlines and migration

Before V49-001, changing `runtimeRequestTimeout` also changed Scheduler and
Project lifecycle operations and Runtime cleanup. It now controls only HTTP.
Existing files without the new blocks receive the defaults above. If a deployment
intentionally depended on the coupling, copy its old value into
`scheduler.operationTimeout`, `projectLifecycle.operationTimeout` and
`runtimeLifecycle.cleanupTimeout`; increase the Project claim duration if needed.
Set finalization and abort budgets explicitly when tuning those phases.

Finalize/abort fan-out uses the earlier of the caller's deadline and the stored
terminal deadline. A cleanup setting no longer silently caps those phases.
Recovery reuses the stored deadline and operation ID; a process restart or config
change cannot grant another full finalization/abort budget. Each release batch
shares one cleanup deadline. Failed-prepare cleanup shares one deadline across
its abort and release steps, and a failed release retains the allocation grant.
Each prepare batch shares one prepare deadline. The Scheduler operation budget
never cuts a Runtime batch: a release may use its whole cleanup budget even when
`scheduler.operationTimeout` is shorter, which then bounds only the durable
release markers around it. Transport timeouts can end individual requests
earlier without releasing ownership or extending an enclosing operation.

`plannerTimeout`, `workerRequestTimeout` and `shutdownTimeout` have separate
meanings. The shutdown timeout applies independently to public request drain,
Scheduler drain and private API drain. Its default is 40s so Runtime cleanup
has time to use its default 30s budget. If Scheduler drain exceeds that timeout,
the Server reports the overrun but waits for its lanes to stop before closing
shared storage. These settings do not alter domain payload limits, heartbeat
leases, model policies or inference retry rules.

## CLI and local Runtime workspace

Both `contractor check` and `contractor context check [name]` use the global
`--timeout` / `CONTRACTOR_TIMEOUT` setting, whose default remains 30s.

Runtime uses `WorkspaceSettings.operation_timeout_seconds`, configured with
`--workspace-operation-timeout-seconds` or
`CONTRACTOR_WORKSPACE_OPERATION_TIMEOUT_SECONDS` (default `30.0`; seconds as a
finite positive number). CLI overrides environment. An explicit override requires
`--workspace-storage local`; setting it for memory or disabled workspaces fails.
The value applies to local direct filesystem operations and close waits, including
serialization and initialization. It is process-local and is not advertised as a
Worker capability or placed into Allocation settings.

Initialization and close use the earlier of this operation budget and the
supplied enclosing deadline. Allocation release, rollback and terminal cleanup
forward their remaining deadline into close. An expired wait fences the workspace
but keeps its physical I/O and disposal tasks owned until they actually finish.
A release retry can resume idempotent cleanup and join the same disposal task;
it cannot reuse the slot or remove storage while the original I/O is running.
Already saved finalize/abort deadlines remain unchanged on retry. A completed,
failed release attempt retains the existing ability to retry physical cleanup
under a new release attempt budget.
