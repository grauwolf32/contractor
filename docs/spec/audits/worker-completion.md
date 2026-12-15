# Audit Worker completion

Requirement prefix: `AWC` · [Specification index](../README.md)

## Purpose and scope

This document owns the opt-in `audit-check-results@1` completion strategy
implemented by `audit-results@2`. The current strategy consumes the trusted
common Task context and publishes ordinary common JSON conclusions; Server
collection adds system provenance and retained Finding receipt references.
AWC-R127 through AWC-R129 define the current boundary. Older task-ZIP,
execution-manifest and `check-results` package authoring below is retired and
provides no alternative Runtime reader or completion path.

It extends the ordinary Worker result path ([worker](../execution/worker.md))
and Audits ([audits](audits.md)). Where those documents describe mandatory LLM
serialization or one-shot Audit submission, this document defines the
explicit opt-in exception. It does not replace ordinary Workflow
finalization.

It leaves to other documents:

- The common Runtime-owned semantic completion boundary and its `continue`,
  `complete` and `fail` outcomes ([WRK-R62](../execution/worker.md)); the
  binding of a prepared completion implementation, including the Audit
  implementation in `toolsets/audit_results`, to its trusted contract and
  required tools under one owner ([WRK-R63](../execution/worker.md)); the
  ordinary completion strategy, its result finalizer and the optional terminal
  summarizer ([WRK-R43](../execution/worker.md),
  [WRK-R64](../execution/worker.md)); `StageContentRequest`, `WorkerResult`,
  `WorkerFailure`, `WorkerCompletion` and the trusted artifact projection:
  [worker](../execution/worker.md).
- `AllocationSpec`, Runtime capability discovery and placement:
  [control-plane](../execution/control-plane.md).
- Planner deadlines: [planners](../execution/planners.md).
- AgentTemplates, ModelPolicies, toolset selection and Worker budgets:
  [agent-templates](../configuration/agent-templates.md).
- The AuditProfile and its Workflow bindings, item task packages and their
  `profile_mode`, the assessment vocabulary and the `check-results` package
  with its hard limits: [audits](audits.md).
- Child Run submission, collection, the trusted importer and Audit retry
  policy: [execution](execution.md).
- Evidence retention and acceptance: [review and
  reports](review-and-reports.md).
- The `finding` tool and the `client_key` it returns:
  [findings](../findings/findings.md).
- Create-only CAS writes and the write fence:
  [artifact-store](../artifacts/artifact-store.md).
- `ExecutionReport` and the model-content telemetry policy:
  [observability](../platform/observability.md).
- Shared registries: [limits](../platform/limits.md),
  [errors](../platform/errors.md), [failure
  model](../platform/failure-model.md) and
  [lifecycle](../platform/lifecycle.md).

## Concepts

Terms are defined once in [the glossary](../glossary.md); the ones this
document owns are:

- **Audit-check completion contract.** `audit-check-results@1`, the opt-in
  completion strategy that a trusted Audit check binding pins to one logical
  Worker; it replaces the ordinary LLM serializer with Runtime-side result
  collection, a completeness gate, deterministic publication and a
  Runtime-authored `WorkerResult`.
- **`workerCompletion`.** The field of an AuditProfile check-workflow binding
  that selects the contract kind and, through `stage` and `agent`, the one
  logical Worker it applies to.
- **Completion contract.** The optional, Server-pinned
  `AllocationSpec.completionContract` that carries the contract kind, the exact
  task and execution-manifest refs and the versionless result binding to
  Runtime.
- **Result collector.** The bounded, invocation-local collection of accepted
  check results that `submit_result` builds.
- **Item revision.** The invocation-local positive revision of one accepted
  item, starting at 1.
- **Receipt.** The `recorded` response to an accepted submission; it is not an
  ArtifactRef and claims neither publication nor Audit acceptance.
- **Replay.** A repeated submission of identical canonical content, which
  returns the existing receipt without incrementing the item revision.
- **Seal.** The atomic freeze of a full valid collection at a normal
  completion, after which submissions and updates are rejected.
- **Reminder.** The deterministic, Runtime-authored continuation that names the
  missing trusted item keys.
- **Deterministic publication.** The phase in which the common finalizer's
  Audit strategy builds the `check-results` package from the sealed collection
  and writes it to the Server-declared result binding without the model.
- **Completion facts.** The bounded `completion` diagnostics object: contract
  kind, phase, accepted and total counts, reminder count and failure code.

## Model

### Completion strategies

The Worker completion boundary selects one of two strategies:

| Selected contract | Completion behavior |
| --- | --- |
| Omitted / ordinary | Existing terminal text → one-shot tool-free LLM serializer → trusted projection. Existing optional summarizer remains unchanged. No mandatory Audit tool check. |
| `audit-check-results@1` | Check Runtime's validated per-item collection → seal → deterministic ZIP publication → Runtime-authored WorkerResult. No LLM serializer. |

Under the Audit-check strategy the boundary outcomes of
[WRK-R62](../execution/worker.md) are: `continue` with a reminder while items
are missing (AWC-R72); `complete` with the Runtime-constructed
`WorkerResult` after verified publication (AWC-R100); and `fail` with a
stable failure code ([errors](#limits-failures-and-errors)).

### Activation path

```mermaid
flowchart TD
    B["AuditProfile check-workflow binding<br/>workerCompletion: audit-check-results@1"]
    S["Trusted Audit Run-creation service<br/>checks AuditExecution ownership and kind: check"]
    R["Child Run snapshot"]
    C["Scheduler and Control Plane"]
    A["AllocationSpec.completionContract"]
    P{"Runtime advertises the contract<br/>and the selected toolset capability?"}
    V["Runtime validates exact task and manifest identity,<br/>then starts work"]
    F["Placement or direct prepare fails closed"]
    B --> S --> R --> C --> A --> P
    P -- yes --> V
    P -- no --> F
```

### Collection

Collection state is keyed by `(allocation, invocation, pinned task-set
digest)`. For each accepted item it holds the current canonical data, the item
revision and a bounded replay identity. A receipt reports the item's key and
revision(s) and the progress of the whole collection.

### Completion phases

The completion facts report one of five phases:

```mermaid
stateDiagram-v2
    [*] --> collecting
    collecting --> collecting: normal model finish with items missing, reminder (at most 2)
    collecting --> sealed: normal completion with a full valid collection
    collecting --> failed: reminders exhausted (audit_result_incomplete), or hard budget, deadline, cancellation, write-fence or sandbox failure
    sealed --> publishing
    publishing --> published: exact revision verified
    publishing --> failed: audit_result_publication_conflict, audit_result_publication_failed or cancellation
    published --> failed: cancellation or session cleanup failure after the ZIP was written
    published --> [*]
    failed --> [*]
```

### Publication

```mermaid
sequenceDiagram
    participant F as Finalizer (Audit strategy)
    participant A as ArtifactStore
    F->>F: Build the canonical ZIP from the sealed collection
    F->>A: Create-only CAS write at the Server-declared result binding
    alt created
        A-->>F: exact revision
    else create conflict, or ambiguous or retryable transport outcome
        F->>A: Bounded exact-content read-back
        alt same bytes and media type
            A-->>F: exact revision
        else different content
            Note over F: audit_result_publication_conflict, never overwritten
        else not established after a transport outcome
            F->>A: At most one additional write of the identical sealed bytes
        end
    else authentication, authorization or write-fence rejection
        Note over F: terminal for this publication, no transport retry
    end
    Note over F,A: At most two writes and two read-backs, each request within requestTimeoutSeconds, all under the Planner deadline and four request budgets plus 1 s
    Note over F: success not established: audit_result_publication_failed
```

## Requirements

### Strategy scope

**AWC-R1.** The `audit-check-results@1` contract is an opt-in strategy at the
common Worker completion boundary ([WRK-R62](../execution/worker.md)), enabled
only by the trusted Audit check binding (AWC-R15). It replaces the ordinary LLM
serializer ([WRK-R43](../execution/worker.md)) for the selected Worker without
changing ordinary Workflow behavior.

**AWC-R2.** The strategy uses the same semantic completion boundary as ordinary
completion, before terminal `WorkerCompletion` and not during allocation drain,
and does not invoke the ordinary LLM serializer.

**AWC-R3.** The strategy performs its completeness gate before terminal State
or session teardown, may continue the same invocation within its remaining
budget, and supplies only Runtime-verified publication receipts. Its phase,
failure and accounting rules supplement the ordinary serializer rules of
[worker](../execution/worker.md).

**AWC-R4.** Ordinary Workflows do not acquire this completion rule, and
ordinary Workers without an Audit toolset retain ordinary completion behavior.

**AWC-R5.** Existing deployed Runs and immutable snapshots keep their current
behavior until an explicitly versioned configuration selects this contract; a
retained snapshot that selects `audit-results@1` is the exception (AWC-R19).

**AWC-R124.** Existing resolved snapshots are not rewritten by a catalog
reload.

**AWC-R6.** The strategy does not change durable import, atomic batch
acceptance or retry ownership, which remain as specified in
[execution](execution.md).

### Trusted activation

**AWC-R7.** The activation source is the `workerCompletion` field of an
immutable AuditProfile check-workflow binding, which names the contract kind
`audit-check-results@1`, a `stage` and an `agent` ([example](#examples)). The
binding's existing inputs, parameters and outputs mappings remain required.

**AWC-R8.** `stage` and `agent` select exactly one logical Worker in the
resolved Workflow (LIM-AWC-1), not a physical Runtime. Other stages and Workers
are not implicitly enrolled.

**AWC-R9.** Version 1 of the contract requires the selected stage to use
`passthrough@1`, with one Worker responsible for the entire assigned task set.
Subdividing the batch among Streamline or Router subtask invocations is outside
this version.

**AWC-R10.** The selected stage's declared result binding must feed the check
binding's canonical logical `result` output.

**AWC-R11.** The selected AgentTemplate must explicitly select
`audit-results@2` with `read_audit_task`, `submit_result` and `submit_results`, and
must not select legacy `audit-results@1` at the same time.

**AWC-R12.** Audit completion rejects effective terminal summarization. An
isolated `compact@1` policy may wholly replace the selected template's
summarizer; selecting that summarizer through `template@1` still fails. This
restriction does not affect ordinary Worker summarization, whose trigger rules
apply to the ordinary completion strategy ([worker](../execution/worker.md)).

Rationale: a tool-free summary cannot replace missing check submissions.

**AWC-R13.** These constraints are validated against every reachable escalation
variant of the selected stage, including replacement AgentTemplates and result
mappings. Changing an execution configuration must not remove the gate, select
`audit-results@1`, enable terminal summarization or change the pinned task or result
ownership.

**AWC-R14.** Server authoring descriptors must register `audit-results@2`
separately from Runtime capability advertisement.

**AWC-R15.** Only the trusted Audit Run-creation service may activate the
binding, after checking actual AuditExecution ownership and `kind: check`.
Discovery, assessment and other role kinds cannot select it.

**AWC-R16.** Ordinary public Run creation cannot set the contract, including
when it uses the same Workflow or spoofed Audit labels. Run labels, task text,
tool names and model function calls are never activation signals.

**AWC-R17.** Every bundled Audit profile selects this strategy, pinned at
version 1. Bundled Audit Workflows require their profile-supplied contract and
cannot run as ordinary Runs without it.

### Toolset availability

**AWC-R18.** Runtime exposes `audit-results@2` only with a trusted Worker
completion contract. Selecting `audit-results@2` without a trusted contract is
a preparation error, also during direct prepare, and not an implicit change of
ordinary completion behavior.

**AWC-R19.** `audit-results@1` is not registered in Server descriptors or
Runtime factories and is unavailable in both Server configuration and Runtime
discovery. Catalogs selecting it are rejected; retained snapshots selecting it
cannot be placed and must be recreated with the current catalog (FAIL-AWC-1).

### Pinning and propagation

**AWC-R20.** The Server snapshots the choice with the child Run and propagates
it through the Scheduler and the Control Plane into the optional
`AllocationSpec.completionContract`
([control-plane](../execution/control-plane.md)); its shape is given under
[Interfaces](#interfaces).

**AWC-R21.** The contract's refs and its versionless output binding are derived
from the resolved input, Stage and output mappings; they are not additional
operator or model authorities. They must agree with the AllocationSpec grants
and the `StageContentRequest` result binding.

**AWC-R22.** Runtime validates the exact task and manifest identity before
starting work.

**AWC-R23.** The contract grants no new Project or Audit mutation and no
foreign-scope artifact authority.

### Runtime capability and placement

**AWC-R24.** Runtime advertises `capabilities.completionContracts` containing
the supported contract IDs. Omission means no new contracts are supported.
`audit-check-results@1` is supported when at least one probed WorkerRuntime
implements the strategy and the probed `audit-results@2` capability exposes
`read_audit_task`, `submit_result` and `submit_results`. Only `adk@1` implements it;
`tool@1` never carries a completion contract
([SCN-R2](../tools/scanners.md)).

**AWC-R25.** Placement requires both the contract and the selected toolset
capability. Unlike resource diagnostics, completion-contract support constrains
placement and direct preparation and fails closed when unsupported; direct
prepare also rejects unknown or unsupported contracts (FAIL-AWC-1).

**AWC-R26.** Retry and placement preserve the pinned choice and must never
downgrade silently to ordinary completion on an older Runtime (FAIL-AWC-1).

### Invocation deadline

**AWC-R27.** The Planner sends its effective Worker-call deadline in the
private `StageContentRequest.deadline` ([WRK-R6](../execution/worker.md)).
Runtime converts it to a monotonic deadline once, at invocation start;
continuations do not reset it.

**AWC-R28.** The Stage/Planner deadline, not `requestTimeoutSeconds`, bounds
the whole Audit invocation and any coordinated model-recovery wait.

### Result tools

**AWC-R30.** `audit-results@2` keeps the read tool `read_audit_task` and
exposes separate bounded single-item and complete-batch submission tools.

**AWC-R31.** `read_audit_task` returns the validated ordered assignments,
objectives, optional exact hypotheses and ground materials. Each material has
its exact descriptor and a common artifact source selector. A displayed ground
is not an accepted check-evidence association; reading the task records no
source interpretation and publishes no conclusion.
Each displayed member includes a derived `verdict_required` boolean: true for
hypothesis and Finding-validation members, false for exploration. This is
model-facing guidance over the trusted assignment, not a model-writable field;
both submission tools enforce the same rule.

**AWC-R32.** `submit_result` records one bounded judgment through the Audit owner. Its only
model fields are:

```text
submit_result(item_key, rationale, limitations, verdict=None)
```

**AWC-R33.** `limitations` is a native or once-serialized JSON string array,
including an empty array. Runtime assembles exact source and annotation
materials, tested conditions and attributed limitations from earlier
Server-accepted `evidence` records for this item. It merges distinct condition
notes and limitations within the existing collection bounds and freezes them
in the accepted item revision. Ground-only material, incidental captures,
Finding prose and unconfirmed receipts are not automatically check evidence.
The final tool accepts no evidence inventory, request IDs, tested-condition
inventory, identity, revision or replacement flag, including removed keys with
null. A malformed or over-bound judgment leaves the collection unchanged.

**AWC-R34.** `item_key` is required even for a single-item assignment and
must come from the trusted task set. Runtime derives task identity and
hypothesis association from that member.

**AWC-R35.** Runtime injects the invocation identity for Finding association
and registers proposal receipts through the shared Finding publisher.
The model supplies no proposal-key list in a conclusion.

**AWC-R36.** A member with a hypothesis requires `verdict` to be `supported`,
`refuted` or `inconclusive`. Exploration omits `verdict`. Supported and refuted
require tested conditions and selected evidence. Inconclusive requires at
least one limitation. These rules are shared by both submission tools.

**AWC-R37.** Task reading and result submission identify no Audit and change no
assignment. The evidence operation retains explicit sources under AWC-R133;
it does not bypass trusted membership, source authority or result normalization.

**AWC-R38.** All completion tools use the invocation's validated snapshot of the exact
contract input refs. Reading the current `inputs/task` or
`inputs/execution_manifest`, as `audit-results@1` did, is insufficient: later
alias changes must not change the assignment or what `read_audit_task` presents
as authoritative.

### Batch and incremental submissions

**AWC-R39.** `submit_results(items)` accepts a complete JSON array
of flat conclusions with the same content fields as AWC-R32 and a required
`item_key` on each. Each assigned key occurs exactly once. Input order is
arbitrary; receipts and assembled output use trusted assignment order.
The tool forbids `expected_revision`. Runtime validates every member and the
complete key set before accepting the batch.

**AWC-R40.** Incremental scalar calls may arrive in any order, including
parallel calls; a lock serializes acceptance.

**AWC-R41.** When the batch form follows incremental submissions, already
recorded identical members are replays and absent members are creates. Any
changed existing member conflicts and leaves the entire collection unchanged
(FAIL-AWC-2).

**AWC-R42.** Corrections use scalar calls for the same item key; the batch
form does not silently replace items. No model-supplied revision or replacement
flag is required.

**AWC-R43.** Each accepted item has a positive correction generation starting
at 1. Runtime captures its base privately; Server compares the generation and
retains the exact judgment atomically. The model supplies no generation.

**AWC-R44.** A scalar submission creates an unrecorded item. Runtime captures
the internal item generation before asynchronous preparation.

**AWC-R45.** Identical canonical content repeated without a revision returns
the existing receipt without incrementing the revision (FAIL-AWC-2).

**AWC-R46.** Different content in a subsequent model response replaces the
previous conclusion. Different sibling updates in one model response share its
starting generation; at most one can replace the item (FAIL-AWC-2).

**AWC-R47.** Runtime atomically replaces an item against its captured internal
generation and increments its revision. A stale admitted operation fails without
mutation. Compaction preserves the collection and its generations (FAIL-AWC-2).

**AWC-R48.** Identical current canonical content returns its current receipt.
A technical retry preserves its original admitted generation and cannot replay
old content over a newer conclusion. A new later model call with that old
content is a new semantic replacement, allowed before sealing (FAIL-AWC-2).

**AWC-R49.** A successful receipt reports `status: recorded`,
`persistence: accepted`, exact saved judgment materials, correction metadata,
accepted/total counts, missing item keys and completeness. It follows Server
acknowledgement. The all-item terminal publication, Run outcome and Audit
collection remain separate facts. An unconfirmed write cannot increase the
local accepted count or satisfy completion.

**AWC-R50.** The collector keeps current acknowledged data and bounded private
generations. Immutable Server receipts retain accepted corrections within the
existing execution record/byte bounds; history cannot grow without bound.

**AWC-R51.** Repeating or correcting a call still consumes normal tool budget.

### Local validation

**AWC-R52.** The collector validates before mutation: assigned membership,
the closed verdict vocabulary, bounded text/arrays, hypothesis presence and
explicit check-evidence associations. It does not infer semantic coverage.

**AWC-R53.** A supported/refuted hypothesis judgment needs selected evidence and
tested conditions; neither grounds nor a completion claim substitute for them.

**AWC-R54.** Exploration omits verdict; a hypothesis check supplies one. The
common structural gate checks selected exact sources and attributed notes.
Scenario-specific methodological instructions do not become an invented
deterministic evidence-sufficiency or endpoint-coverage detector.

**AWC-R55.** Assignment, scope and allowed operations come from the pinned
Task/Run authority. A supported judgment does not expand that authority.

**AWC-R56.** Malformed input differs from a valid model-authored inconclusive
judgment. The latter requires an attributed limitation, may settle the attempt
and does not require an automatic repeat or a conclusive security claim.

**AWC-R57.** Shared Go/Python fixtures must cover the task-local
evidence-contract rules as well as checklist evidence.

**AWC-R58.** Validation errors identify the field or item and the missing kinds
without copying raw source, summaries or credentials.

**AWC-R59.** Runtime owns source interpretation. Server validates normalized
input, allocation/assignment authority, exact retention, bounds and receipts.
Final intake independently verifies the published set against latest accepted
judgments; a terminal file alone cannot invent acceptance.

**AWC-R60.** The collector applies the existing limits:

| Bound | Limit | Registry |
| --- | --- | --- |
| Assigned items | at most 64 | [LIM-AUD-3](../platform/limits.md) |
| Rationale | at most 64 KiB UTF-8 per judgment | LIM-AWC-2 |
| Assembled conditions and limitations | at most 512 distinct values per list | LIM-AWC-3 |
| Finding receipt references | at most 128 per normalized item; never supplied by the model | LIM-AWC-4 |
| Evidence records | at most 256 across the whole batch | LIM-AWC-5 |
| Canonical collected data | at most 8 MiB | LIM-AWC-6 |
| Final ordinary JSON | the same canonical document allowance | LIM-AWC-6 |

**AWC-R61.** Replacements are charged by prospective total size, not just the
new item's size.

**AWC-R62.** The collector validates prospective encoded member and package
bounds before accepting a submission, so that a locally accepted complete set
is serializable.

**AWC-R63.** An invalid call consumes no stored item revision and never erases
an earlier valid result (FAIL-AWC-2).

**AWC-R64.** The publisher owns the pure canonical encoder and size calculation
that the collector uses for prospective validation, including per-member limits and ordinary JSON metadata. The collector must not maintain a second, approximate
encoder.

**AWC-R125.** Preparation decodes, matches and validates the pinned task and
execution-manifest bytes once per allocation, outside the event loop, with the
existing membership, order, digest and owner checks and failure classes. Every
invocation's collector and the finalizer reuse that immutable decoding and
never decode the inputs again. Each admission still encodes its whole
prospective collection (AWC-R62). Admission and final encoding run outside the
event loop while the collector's serialized admission owner waits for them; a
cancellation is delivered only after the encoding returns, accepts nothing and
leaves the collection unchanged (FAIL-AWC-2). Discard waits for an admission in
progress, so no encoding outlives its invocation.

### Collection state

**AWC-R65.** Collection state belongs to `(allocation, invocation, pinned
task-set digest)`. Even shared ADK sessions do not carry accepted results into
another invocation.

**AWC-R66.** Collection state is outside model-editable ADK State and public or
live-state raw content, and cannot be restored from conversation, metrics or
prior tool-call names.

**AWC-R67.** Cancellation, failure, release and process loss clear private
collection state. Server-accepted evidence, Findings and judgments survive.
The terminal collector recovers exact latest receipts without a model call or
target work. It does not resume private execution or turn the Run into success.

### Completion gate and bounded continuation

**AWC-R68.** Success requires a valid accepted submission for every assigned
item. A proposed tool call, an unsuccessful call, a textual claim of
completion, or one successful submission in a larger batch cannot satisfy it.

Rationale: the earlier `MandatoryToolCallback` inspires the bounded reminders
only; its proposal-based call tracking over the agent instance's lifetime is
not sufficient.

**AWC-R69.** This is a condition for successful completion, not an exactly-once
tool-call or eventual-success guarantee. A model may never submit valid data,
and bounded continuation then fails the invocation. Duplicate calls can occur.

**AWC-R70.** Accepted collection, published artifact and importer-accepted
Audit coverage remain three different facts.

**AWC-R71.** At each normal model finish, including meaningless terminal
prose, the common completion boundary dispatches to the pinned strategy.
The Audit-check strategy consults accepted collector state. An unusable
main response subject to [WRK-R198](../execution/worker.md) first consumes
the common correction allowance. A second consecutive rejected response
fails the invocation without triggering a separate Audit reminder.

**AWC-R72.** If items are missing, Runtime supplies a deterministic reminder
naming the missing trusted item keys and instructing the model to use
`submit_result`, `submit_results` or `read_audit_task`. No untrusted tool error text is
promoted into control instructions.

**AWC-R73.** At most two reminders are allowed per invocation, independently of
item count (LIM-AWC-7). A reminder is bounded by the existing 64-item
identifier limits ([LIM-AUD-3](../platform/limits.md)).

**AWC-R74.** Reminders continue the same invocation and session with the same
ModelPolicy and counters; no reset, hidden model call, second A2A invocation or
increased deadline is allowed.

**AWC-R75.** The model may truthfully submit `blocked`, `inconclusive` or
`not-tested` where the existing task contract permits; Runtime never invents
those entries itself.

**AWC-R76.** One logical Worker invocation is separate from repeated ADK runner
turns. A continuation must not repeat `begin_invocation`/`prepare_invocation`,
reset the instrumentation reducer or tool ordinals, clear observed refs, or
erase the collector.

**AWC-R77.** Final State and cleanup occur once per logical invocation.

**AWC-R78.** The `before_run_callback` consumes a one-use preparation token;
simply wrapping `runner.run_async` in a loop is not sufficient.

**AWC-R79.** After the reminder allowance is exhausted, the strategy returns
retryable `audit_result_incomplete` with safe counts and missing identifiers
(FAIL-AWC-3).

**AWC-R80.** Existing hard budget, deadline, cancellation, write-fence and
sandbox failures take precedence and neither grant another reminder nor trigger
publication. A failed or cancelled main invocation cannot be converted into
success merely because its collection is full (FAIL-AWC-3).

**AWC-R81.** Stage and Audit policies, not the retryable flag, decide whether a
new attempt is submitted.

**AWC-R82.** Consuming the last permitted model or tool call is not itself a
budget failure: a normally completed full collection may publish without
another call. Actual budget exceptions or overshoot still fail.

**AWC-R83.** An incomplete-check reminder or new SDK turn cannot obtain extra
call capacity. Only a confirmed `compact@1` checkpoint renews both call windows
under AWC-R130 and WRK-R185/R186; without it, exceeding a limit stops continuation.

**AWC-R84.** Once a normal completion has a full valid collection, Runtime
atomically seals it; further submissions and updates are rejected
(FAIL-AWC-2).

**AWC-R85.** The deterministic publication phase must not return control to the
model or modify the sealed contents.

### Deterministic publication

**AWC-R86.** The common finalizer's Audit strategy, not the model-visible tool,
builds the existing `check-results` package ([AUD-R131](audits.md)). The
importer and wire package formats are kept: `manifest.json`,
`check-results.json`, optional `evidence.json` and evidence members.

**AWC-R87.** The package uses trusted task order regardless of submission
order, stable member and evidence IDs, canonical JSON, fixed ZIP timestamps and
permissions, and stored compression.

**AWC-R88.** For identical sealed values and pinned manifest bytes the
resulting ZIP is byte-identical; wall clock, random IDs and submission or
update order cannot affect it. Proposal invocation identities remain meaningful
inputs, so identical bytes are not promised across different invocations that
select proposals.

**AWC-R89.** The finalizer writes only the Server-declared output binding,
using create-only CAS ([artifact-store](../artifacts/artifact-store.md))
(FAIL-AWC-4).

**AWC-R90.** On a create conflict or an ambiguous transport outcome, a bounded
exact-content read-back may recognize the same bytes and media type at that
binding and return its exact revision. A create conflict permits comparison,
not overwrite; retryable transport errors permit reconciliation (FAIL-AWC-4).

**AWC-R91.** Different content at the binding is
`audit_result_publication_conflict`; the finalizer never overwrites it.

**AWC-R92.** The finalizer retries only the identical sealed bytes, within the
existing deadline and a finite policy that permits at most one additional
write, that is at most two writes (LIM-AWC-8) and two read-backs (LIM-AWC-9) in
total. There is no model repair or re-execution.

**AWC-R93.** Each artifact request has its own `requestTimeoutSeconds` budget,
and all attempts remain under the Planner deadline and a finite publication cap
of four request budgets plus one second for local work (LIM-AWC-10). The
package-size response bound still applies.

**AWC-R94.** If success cannot be established, the strategy returns
`audit_result_publication_failed`.

**AWC-R95.** Size and input-contract errors are non-retryable, transport errors
are retryable, and a conflicting existing output is non-retryable for this
contract. Authentication, authorization and write-fence rejections are terminal
for this publication and do not become transport retries (FAIL-AWC-4).

**AWC-R96.** These failures are translated at the Audit boundary, so that
generic exception handling does not record a programmatic publisher failure as
an LLM error.

**AWC-R97.** The result binding is Run-scoped, not Stage-attempt-scoped. If a
failed attempt already wrote it, a later attempt in the same Run must collect
and seal its own complete set before comparing bytes. Equal bytes may be
recognized; different bytes, including changed proposal invocation identities,
fail with `audit_result_publication_conflict` (FAIL-AWC-5).

**AWC-R98.** Existing bytes never seed the new collector.

**AWC-R99.** A fresh Audit-level retry creates a new child Run and therefore a
fresh result binding. Version 1 does not promise transparent recovery by Stage
retry after publication, and no automatic revision overwrite is introduced.

### Trusted result

**AWC-R100.** After verified publication, Runtime constructs the `WorkerResult`
directly from the request's authoritative subtask ID, a bounded deterministic
completion summary, the finalizer's verified exact artifact receipt, normal
trusted observations and `summarized=false`.

**AWC-R101.** There is no LLM serializer, invented tool call or model token
charge for this work.

**AWC-R102.** Exact receipts from this trusted finalizer are an explicit
extension of tool-observed artifact projection
([WRK-R56](../execution/worker.md)), not an invitation to accept model-authored
artifact refs.

**AWC-R103.** Trusted completion fields enter the common Runtime result
assembly directly, without a synthetic model-JSON wrapper. Runtime validates
the fresh text and identity fields, projects artifacts against the request's
bindings, and retains the actual text, result and `WorkerCompletion` bounds.

**AWC-R104.** The size of an intermediate ASCII-escaped JSON representation is
not an additional Audit completion limit. Ordinary finalizer and terminal
summarizer outputs still pass through the bounded model-JSON decoder before the
same result assembly.

**AWC-R105.** The common lifecycle path still applies cancellation and write
fencing, terminal State, cleanup and `WorkerCompletion` publication.

**AWC-R106.** If cancellation wins after the artifact write, the artifact may
remain for diagnostics but cannot imply Run success or accepted Audit coverage
(LIFE-AWC-2, FAIL-AWC-4).

**AWC-R107.** The Scheduler and the Planner validate Stage outputs; the Audit
importer independently validates and atomically accepts the full set
([execution](execution.md)).

### Completion diagnostics

**AWC-R108.** Bounded completion facts are exposed through the existing typed
report and diagnostic mechanisms: contract kind, phase (`collecting`, `sealed`,
`publishing`, `published` or `failed`), accepted and total counts, reminder
count and a stable failure code.

**AWC-R109.** Terminal facts are persisted so that failed Runs can distinguish
incomplete collection, publication failure and ordinary LLM serialization
failure (LIFE-AWC-3).

**AWC-R110.** Missing item IDs belong in bounded diagnostics, not in metric
labels, and no evidence, source or summary bodies are added to reports. The
existing opt-in model-content telemetry policy
([observability](../platform/observability.md)) remains unchanged.

**AWC-R111.** `ExecutionReport.completion` and the optional `completion` of the
live allocation metrics carry the latest invocation's facts, not a history of
item data (LIFE-AWC-3).

**AWC-R112.** The `completion` object has these fields (LIM-AWC-11):

| Field | Values |
| --- | --- |
| `kind` | Contract kind |
| `phase` | One of the phases listed in AWC-R108 |
| `acceptedCount` | 0..64 |
| `totalCount` | 1..64 |
| `reminderCount` | 0..2 |
| `failureCode` | Bounded; present for failed completion |

**AWC-R113.** The `sealed`, `publishing` and `published` phases require all
assigned results.

**AWC-R114.** Ordinary Workers and historical reports omit the field.

**AWC-R115.** A `completion` object whose `kind` is not the contract kind
`audit-check-results@1` or whose `phase` is not one of the phases of AWC-R108
is malformed, like a known object that breaks AWC-R112 or AWC-R113. No consumer
drops or ignores it: the private JSON Schema, the Server and the Runtime reject
the message that carries it as a whole, and they give every case of the shared
fixture
[`diagnostics.json`](../../../api/testdata/audit-completion/diagnostics.json)
the same verdict (FAIL-AWC-7):

- The Server decodes the object with a validation error, so the containing
  `ExecutionReport` or live allocation metrics fail to decode. A final or abort
  response from the Runtime is an invalid lifecycle response: the allocation
  gets the incomplete placeholder report with `allocation_report_unavailable`
  ([OBS-R37](../platform/observability.md)), and the Stage result and
  termination are unchanged ([OBS-R38](../platform/observability.md)).
- A live Worker State read fails with the non-retryable
  `worker_state_response_invalid`; the Planner's State projection answers the
  non-retryable `worker_state_unavailable`, and the Stage continues.
- The Runtime models the object with the closed kind and phase sets, so its
  producer cannot record an unknown value. Its State endpoint validates every
  snapshot at the wire boundary and answers non-retryable
  `503 agent_state_unavailable`
  rather than serving the snapshot without the object.
- Reports are validated before they are stored and are read back with the same
  strict decoder.

Rationale: a misspelt phase must surface as a rejected report or State read,
not as a report that silently lacks its completion facts.

**AWC-R116.** The optional object is bounded to 4 KiB at the wire boundary
(LIM-AWC-12), measured as compact UTF-8 JSON by the shared private-wire byte
rule of WRK-R37. Formatting whitespace and unnecessary escape spellings do not
consume the bound; Go and Python apply the same verdict to the whitespace-padded
case in `diagnostics.json`.

**AWC-R117.** Public attempt diagnostics retain these facts through the
existing report projection and explicitly distinguish publication from Audit
evidence acceptance.

**AWC-R118.** Phase publication only synchronizes facts; it charges no model
call, tool call or token usage.

**AWC-R119.** Invalid submit calls remain real failed tool calls. Reminders use
the existing invocation budget.

**AWC-R120.** Cancellation and session cleanup failure after the ZIP was
written change the completion diagnostics to `failed`, preserving the recorded
count and leaving the existing output intact. Publishing these late facts does
not complete the invocation a second time (FAIL-AWC-6).

### Bundled checklist profile

**AWC-R121.** The bundled checklist profile is `source-checklist@8` →
`audit-source-check@9` → `audit_source_checker@8`, with a separate bounded
`source_checklist_qwen4_32k@1` ModelPolicy. It selects `audit-results@2`, one
`passthrough@1` Worker and no target summarizer.

**AWC-R122.** Its completion-specific instruction explains scalar `item_key`
judgments, Runtime-owned correction generations, explicit evidence and Finding
publication, Server-acknowledged receipts and truthful gaps. Runtime assembles
ordinary JSON and separately publishes the complete terminal set.

**AWC-R123.** Both failed and interrupted transitions end the child Run; the
Audit's existing attempt policy ([execution](execution.md)) decides whether to
create a fresh child Run. A same-Run retry cannot overwrite different bytes or
different invocation-owned proposal IDs.

## Interfaces

- **Activation binding.** Server derives the completion target from the common
  Workflow's task-context/result/tool selection (AWC-R127; see
  [Examples](#examples)).
- **Allocation contract.** The optional `AllocationSpec.completionContract`
  ([control-plane](../execution/control-plane.md)) carries the contract kind,
  the exact `task` and `executionManifest` input refs and the versionless
  `resultArtifact` binding (AWC-R20, AWC-R21):

```yaml
completionContract:
  kind: audit-check-results@1
  task: {namespace: inputs, name: task, revision: exact-task-revision}
  executionManifest: {namespace: inputs, name: execution_manifest, revision: exact-manifest-revision}
  resultArtifact: {namespace: audit-check, name: result}
```

- **Runtime capability.** `capabilities.completionContracts` lists the
  supported contract IDs (AWC-R24).
- **Worker-call deadline.** The private `StageContentRequest.deadline`
  ([WRK-R6](../execution/worker.md); AWC-R27).
- **Tools.** `read_audit_task` (AWC-R31), `submit_result` (AWC-R32)
  and `submit_results` (AWC-R39) of `audit-results@2`; the receipt fields are listed in AWC-R49.
- **Result package.** The `check-results` Audit package ([AUD-R131](audits.md);
  AWC-R86).
- **Completion facts.** `ExecutionReport.completion`
  ([observability](../platform/observability.md)) and the optional `completion`
  of the live allocation metrics ([worker](../execution/worker.md)), with the
  fields of AWC-R112.

## Limits, failures and errors

Registry entries owned by this document:

- [LIM-AWC-1](../platform/limits.md): exactly one logical Worker selected per
  `workerCompletion` contract (AWC-R8).
- [LIM-AWC-2](../platform/limits.md): at most 64 KiB UTF-8 per judgment rationale
  (AWC-R60).
- [LIM-AWC-3](../platform/limits.md): at most 512 assembled conditions or limitations per bounded
  list (AWC-R60).
- [LIM-AWC-4](../platform/limits.md): at most 128 Finding receipt references per normalized item
  (AWC-R60).
- [LIM-AWC-5](../platform/limits.md): at most 256 evidence records across the
  whole batch (AWC-R60).
- [LIM-AWC-6](../platform/limits.md): 8 MiB canonical collected-data budget
  (AWC-R60).
- [LIM-AWC-7](../platform/limits.md): at most two reminders per invocation
  (AWC-R73).
- [LIM-AWC-8](../platform/limits.md): at most two publication writes in total
  (AWC-R92).
- [LIM-AWC-9](../platform/limits.md): at most two publication read-backs in
  total (AWC-R92).
- [LIM-AWC-10](../platform/limits.md): publication cap of four
  `requestTimeoutSeconds` budgets plus one second (AWC-R93).
- [LIM-AWC-11](../platform/limits.md): `acceptedCount` 0..64, `totalCount`
  1..64, `reminderCount` 0..2 (AWC-R112).
- [LIM-AWC-12](../platform/limits.md): `completion` object at most 4 KiB at the
  wire boundary (AWC-R116).

Limits owned elsewhere and applied here: the 64-item assignment bound
([LIM-AUD-3](../platform/limits.md)) and the 16 MiB package bound
([LIM-AUD-9](../platform/limits.md)).

Errors ([registry](../platform/errors.md)):

- `audit_result_incomplete` — retryable; the reminder allowance is exhausted
  while assigned items are missing (AWC-R79).
- `audit_result_publication_conflict` — non-retryable for this contract;
  different content already exists at the Run-scoped result binding (AWC-R91,
  AWC-R97).
- `audit_result_publication_failed` — publication success cannot be
  established; retryability depends on the cause: size and input-contract
  causes are non-retryable, transport causes are retryable, and
  authentication, authorization and write-fence rejections are terminal for
  the publication (AWC-R94, AWC-R95).

Failure outcomes ([failure model](../platform/failure-model.md)):

- FAIL-AWC-1 — placement and direct preparation of an allocation with a pinned
  completion contract (AWC-R25, AWC-R26, AWC-R19).
- FAIL-AWC-2 — `submit_result` changes to the collection (AWC-R41,
  AWC-R44 to AWC-R48, AWC-R63, AWC-R84, AWC-R125).
- FAIL-AWC-3 — the completion gate with an incomplete collection (AWC-R79,
  AWC-R80).
- FAIL-AWC-4 — deterministic publication of the `check-results` package
  (AWC-R89, AWC-R90, AWC-R95, AWC-R106).
- FAIL-AWC-5 — a later attempt in the same Run publishing to an already written
  result binding (AWC-R97).
- FAIL-AWC-6 — cancellation or session cleanup failure after the ZIP was
  written (AWC-R120).
- FAIL-AWC-7 — a `completion` object with an unknown kind or phase, or any
  other malformed one, in a Runtime report or live Worker State (AWC-R115).
- FAIL-AWC-8 — allocation-bound durable evidence and judgment intake,
  receipt reconciliation and interrupted collection (AWC-R133 to AWC-R138).

Lifecycle ([registry](../platform/lifecycle.md)):

- LIFE-AWC-1 — the invocation-local result collection (AWC-R50, AWC-R67).
- LIFE-AWC-2 — the published `check-results` package at the result binding
  (AWC-R106, AWC-R99).
- LIFE-AWC-3 — completion facts (AWC-R109, AWC-R111).

## Security

The trust boundaries are those of [security](../platform/security.md). The
requirements of this document that protect them are:

- activation only through the trusted Audit Run-creation service, never from
  public Run creation, labels, task text, tool names or model function calls
  (AWC-R15, AWC-R16, AWC-R18);
- contract refs derived from mappings, with no new authority (AWC-R21,
  AWC-R23);
- item identities, subject, coverage, execution digest and invocation identity
  derived by Runtime, not by the model (AWC-R33, AWC-R34, AWC-R35, AWC-R37);
- collection state outside model-editable State (AWC-R66);
- no untrusted tool error text in reminders (AWC-R72) and no raw source,
  summaries or credentials in validation errors (AWC-R58);
- no model-authored artifact refs in the trusted result (AWC-R102).

## Observability

Completion facts (AWC-R108 to AWC-R120) extend the
`ExecutionReport` owned by [observability](../platform/observability.md) and
the live allocation metrics owned by [worker](../execution/worker.md). Missing
item IDs stay in bounded diagnostics and never become metric labels
(AWC-R110).

**AWC-R126.** Selected HTTP evidence resolves only from the allocation's bounded
capture buffer and the owning invocation. A common HTTP entry in `evidence.sources`
selects an actual capture during work under AWC-R133 and HTP-R150; final judgments
supply no request-ID inventory. Partial/failed responses retain explicit outcomes,
without a target retry or a mandatory Finding. Accepted source and annotation
materials are frozen into the judgment. Their original Run/invocation identity
and exact bytes remain in the standalone capture envelope; Server owns admission,
member association and ordinary Audit retention. Reusing a source does not create
independent corroboration, and source deletion cannot remove acknowledged
Audit-owned bytes.

## Invariants

- A successful Audit-check completion implies a valid accepted submission for
  every assigned item (AWC-R68).
- Sealed contents never change, and publication never returns control to the
  model (AWC-R85).
- The published ZIP depends only on the sealed values, the pinned manifest
  bytes and proposal invocation identities (AWC-R88).
- An existing result binding is never overwritten (AWC-R91, AWC-R99).
- A continuation never resets the deadline, counters, instrumentation reducer,
  tool ordinals, observed refs or collector (AWC-R27, AWC-R74, AWC-R76).
- Accepted collection, published artifact and importer-accepted Audit coverage
  are distinct facts (AWC-R70).

## Examples

An AuditProfile check-workflow binding that activates the contract:

```yaml
workflows:
  check:
    kind: check
    ref: audit-source-check@9
    # Existing inputs, parameters and outputs mappings remain required.
    workerCompletion:
      kind: audit-check-results@1
      stage: check
      agent: checker
```

## Non-goals

- A mandatory tool policy for ordinary Workflows, a general callback framework,
  a public completion override, a separate partial-check store, batch
  decomposition across Workers, automatic acceptance of Audit evidence, global
  replacement of the ordinary LLM finalizer, and automatic demo rollout.
- Resuming private execution after process loss, a target summarizer, and a
  multi-Worker completion strategy.

## Common completion boundary

**AWC-R127.** RunService derives one completion target from the allowed ordinary
Workflow's declared task-context input, JSON result output and selected
`audit-results@2` Worker. The persisted Run and allocation pin the exact context
ArtifactRef and result target. Scheduler checks the original exact context
before allocation; it never replaces a missing revision with the current binding.
No role name, Round, execution manifest or package inventory grants authority.

**AWC-R128.** The Runtime assembler reads the trusted common context through
the ordinary Artifact client. Model calls submit bounded conclusion content
for a selected member key. The assembler owns completeness, validation and
publication of one ordinary JSON output; the model authors neither final
package structure nor Task/Run/Finding identities. Exploratory work has no
required hypothesis, verdict or Finding. Hypothesis-bound checks follow the
common contract's verdict/context rules without inferring a vulnerability
from support or refutation alone.

**AWC-R129.** Server collection validates a declared common result against
immutable selected Task/Run membership, normalizes evidence to retained exact
Audit materials and adds trusted origins and bounded Finding receipt references.
Normal supporting outputs retain their declared ordinary media types without
semantic reinterpretation. A missing/invalid result is a truthful technical gap;
source or persistence ambiguity never causes repeated target activity.

**AWC-R131.** Audit submission tools accept `limitations` as a native or
once-serialized JSON array; `submit_results.items` has the same explicit array
representation. Evidence selection and condition notes use `evidence` during
work under AWC-R133, independently of the thin final judgment. Before
decoding fields, the complete supplied call must fit the existing LIM-AWC-6
compact UTF-8 byte ceiling, measured incrementally without constructing an
oversized serialization. One envelope and item record may surround a selected
container. Each decoded container obeys TLS-R41. The ordinary item/value/evidence
and final collected-byte bounds remain authoritative. Declared records reject
unknown keys even when decoded from strings; all items validate before batch
mutation. Nested scalar types, evidence authority, assignment order, receipts
and CAS behavior are unchanged. Canonical stored documents remain native JSON.

**AWC-R130.** Isolated `compact@1` continues one logical Audit invocation
through internal SDK turns. The same prepared completion owner and collector
retain exact Task/hypothesis membership, accepted partial conclusions, evidence
and Finding associations; their begin/end lifecycle does not repeat at a
checkpoint. At a settled boundary before another main-model call, Runtime asks
the completion owner whether all assigned results have been accepted. Readiness
is a bounded read of the authoritative collector, without sealing, publication
or spending an incomplete-check reminder. A ready check joins the Runner and
enters the ordinary completion/publication path before pressure, checkpoint
eligibility or another call's budget admission. An incomplete check may compact
and retains the normal completion reminders. Confirmed checkpoints renew both
call windows under WRK-R185/R186. Existing cumulative token budgets, deadlines,
publication receipts, fences and isolated invocation/allocation cleanup remain
authoritative; compaction renews none of those and introduces no new durable state.

Summary text, archived responses and synthetic SDK abort/cancel responses are
history data, never submissions, selected evidence or publication authority.
ADK's generic error event emitted before a callback exception does not itself
identify a completion or compaction request: Runtime classifies the actual
owned exception chain after joining the Runner. Genuine model-response errors
are rejected in the after-model callback before ADK dispatches any tool from
that response. Their usage remains charged, and they fail the check before
completion readiness or compaction control can authorize further work; an error
and a tool call in the same response never submit results or publish output.
Shared compact policies and terminal completion remain rejected in
authoring, reachable execution variants, pinned reads and Runtime admission.

**AWC-R132.** Security investigation instructions start from the assigned objective,
allowed scope and available materials and encourage systematic examination of relevant
known surfaces and controls. A first finding alone is not a completion criterion.
Workers publish evidenced task-related and incidental problems promptly, inspect the
publication response and do so before final result submission. Zero findings remains
valid; neither a mandatory finding count nor a deterministic semantic coverage gate
is implied. Instructions distinguish observations from interpretation and require
truthful examined areas, remaining gaps, uncertainty and known stop reasons within
existing permissions and budgets. This guidance applies across source, HTTP and trace
scenarios without a mandatory plan document, endpoint counter or planner tool.


**AWC-R133.** `audit-results@2` also exports `evidence(item_key, sources,
interpretation, tested_conditions=[], limitations=[])`. It records an explicit
check-specific interpretation of selected actual sources during investigation,
without settling the check or publishing a Finding. Runtime resolves local
operation selections under TLS-R44 through the TLS-R43 source adapters before
submission. Each distinct selected operation adds one exact TLS-R48 record after
the primary materials under the same count, byte and atomic acceptance limits.
Its presence adds provenance and supplies no independent corroboration. The model
selects only a real assigned item key. Server derives Audit,
Task, exact hypothesis, execution, Run, Stage, allocation and agent origin from
the authenticated allocation and accepted execution membership. An annotation
keeps interpretation, actual tested conditions and uncertainty separate from
its retained source descriptors. The Server acknowledgment begins the durability
guarantee; local captures, source reads and private version selections do not.

The allocation-bound `Allocation.SubmitAuditEvidence` RPC accepts a strict versioned
normalized submission: invocationId, submissionId, itemKey, exact sources,
interpretation, testedConditions and limitations. It returns an exact Audit
annotation material, retained Audit sources, frozen ordinary Run input aliases
(selectedSources), itemKey and replayed. Runtime returns ready sourceSelectors
for reusing primary material aliases in Finding/fact. Call records stay in the
receipt and are excluded from these suggested selectors. Reuse the same local
operation selection to attach its provenance to another claim. Source forks, annotation,
Audit links, byte accounting and the receipt commit in one owner transaction,
using existing Artifact bindings/lineage and Audit links. No evidence table,
new journal, durable handle registry or target replay is added.

A frozen selection alias is an `input_fork` directly from the selected
original revision in the same Run. Its name still derives from the exact
submitted ref. Re-selecting an alias takes one lineage hop to the original,
even after multiple selections. Resolve only exact matching frozen targets with
same-Run creation lineage. A name match, a different revision or an
external Workflow input does not establish that relationship. Read lineage
for selected names in batches of at most 32 (LIM-ART-8), with no payload or
history scan. Keep the owner material under the common identity in FND-R241.
Reusing a material preserves the per-occurrence admission charge below.

The natural receipt identity includes allocation, invocation and tool call.
Identical retries replay before source reads, including under an authenticated
read grant after write fencing. A changed request under that identity rejects
with private `FailedPrecondition audit_evidence_conflict` (not retryable). New writes after a
terminal Run/Audit fence reject (`FailedPrecondition audit_evidence_closed` where applicable);
unknown transport/receipt outcomes remain persistence unknown after two
byte-identical attempts. Invalid input is a permanent rejection; storage
transaction conflict retains the ordinary retryable 503 contract.

Each execution collection admits at most 256 annotation/source occurrences and
8 MiB of retained annotations plus selected source bytes; repeated selections
consume that collection bound. Early admission reserves LIM-AWC-13 capacity
for conclusions: evidence admission leaves one receipt slot per assigned member
(at most 64) and 1 MiB. Judgment writes may consume those
reserves within the existing 256-record / 8 MiB execution ceiling and remaining
Audit maxEvidenceBytes; corrections consume the same bounded history. System
stop metadata remains available on Task/attempt rows even when that quota is
exhausted. Existing Audit maxEvidenceBytes accounting also
applies, charging exact retained material once under the existing owner.
Exhaustion rejects atomically with private `FailedPrecondition audit_evidence_limit_exceeded`
(not retryable). Unacknowledged or unselected volatile tails may be unavailable.
Permitted producer Run deletion does not delete the Audit-owned exact bytes.

**AWC-R134.** Allocation-bound `Allocation.SubmitAuditJudgments` RPC accepts normalized
Runtime judgments. Runtime supplies `apiVersion`, its invocation/mutation identity,
`mode` (`single` or `batch`), and items containing private `baseGeneration` and
an assembled conclusion. The model-facing tools remain AWC-R32/R39. Server
resolves the exact execution, Task, optional hypothesis and completion Worker;
only explicitly accepted check-source associations grant evidence membership.
An immutable Audit result Artifact and its existing `audit_artifact_links`
provenance form the natural receipt. Origin and `author: model` are Server
fields. No independent receipt table, result journal or provider parser exists.

**AWC-R135.** Judgment acceptance compares private generations, freezes exact
bytes, charges bounded receipt/source history and links the result in one
transaction under existing allocation, Run, Project and Audit fences. A current
identical conclusion retains its generation. Scalar corrections can advance it;
a batch cannot replace an existing different conclusion. Technical retries keep
the original body/identity/base. Admission scans bounded receipt provenance and
reads exact payloads only for the submitted members and evidence associated
with those members; terminal collection validates the complete retained history.
Receipt ranges and their indexes use bytewise ordering independently of the database locale. An old receipt replay after a
newer correction returns its original receipt and never rolls the current result
back. The typed `stale` result of `Allocation.SubmitAuditJudgments` reports authoritative generations; Runtime may apply
those only to a later model response, with obsolete local readiness cleared.
Identity changes, closed intake and quota exhaustion return nonretryable private
`FailedPrecondition audit_result_conflict`, `audit_result_closed` and
`audit_result_limit_exceeded`. Malformed input is `400 invalid_request`;
storage conflicts use existing `503 storage_transaction_conflict`.

**AWC-R136.** Runtime sends at most twice to reconcile transport ambiguity,
using identical bytes, without target replay. A definite rejection is not
repeated. Unconfirmed acceptance exposes `audit_result_persistence_unknown` and
cannot satisfy the local completion gate. A correction with unknown acceptance
clears that item's local readiness, including an earlier acknowledged value,
until a later response confirms the owner generation. Invalid successful
receipts use the same bounded byte-identical reconciliation; definite API
rejections are not repeated. An already committed but unacknowledged
judgment remains discoverable through its owner receipt after Runtime loss.
Cancellation joins owned work and clears private state; it does not erase a
committed judgment. Compaction preserves the same private bases/acknowledgements.

**AWC-R137.** Terminal collection recovers the latest committed model judgment
per assigned item, including model inconclusive, without a final model call or
target work. A final all-item Artifact must match the latest accepted conclusion
set before trusted publication metadata is added. Failed/cancelled Runs retain
their technical outcome. Model results do not become missing merely because the
all-item publication failed. Final normalization validates the original assignment
and input authority separately from result evidence membership. Only the sources
cited by each conclusion enter its bounded membership context, after checking
against that item's assigned materials and accepted annotations; unused inputs do
not consume selected-evidence slots. Existing bounded attempt policy applies only where
no accepted judgment settles that attempt; inconclusive adds no mandatory retry.

Missing or corrupt exact partial payloads use the existing permanent
`collection-contract-invalid` disposition, including during pause or cancellation.
Its receipt prevents repeated reads; it neither deletes committed judgment bytes
nor invents a model conclusion or a no-accepted-conclusion system record.
Transient read failures leave collection pending.

**AWC-R138.** For an assigned common completion item with no accepted judgment,
terminal collection writes the system stop metadata defined by ACT-R19. This is
bounded Task/attempt owner metadata, independently of remaining selected-material
quota. It cites already held exact sources, copies only observed Run reason and
source (or unknown), and means no conclusion was accepted. It cannot satisfy the
normal Worker gate, assert tested steps, imply evidence insufficiency, classify
an ordinary HTTP failure as global target unavailability, or synthesize semantic
coverage. Unassigned work receives no fabricated invocation or judgment.

**AWC-R139.** The same completion strategy, collector, deterministic publisher,
source preparation and evidence/judgment acceptance support an ordinary
Finding-bound Run under FND-R243 through FND-R245. The exact common context is
a closed union: Audit ID and Task members, or Project ID, Finding binding and
one matching Finding member. Mixing the two kinds is invalid. A Finding member
requires a scoped verdict by ACT-R4 without a synthetic hypothesis. Server
assigns result provenance from the pinned Run; model arguments supply neither
owner nor Finding/Task identity. Private receipt generations identify exactly
one Task or Finding. Runtime validates returned material scope and member
identity against that exact prepared context, including during lost-reply
reconciliation and corrections.

**AWC-R140.** Model-facing descriptions distinguish retaining evidence for
the assigned Audit item from publishing a Project claim. The Server derives
the optional hypothesis revision from that assignment under AWC-R133.
Only an available, separately selected Project facade can publish a problem
or informational observation under [FND-R210](../findings/findings.md).
Neither the presence of evidence nor the checking verdict automatically
publishes a Project observation. A role without a publisher must be able to
finish its evidence work without a direction to call an unavailable tool.
