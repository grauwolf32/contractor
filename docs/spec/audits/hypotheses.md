# Hypotheses produced by Workflows

## Purpose and scope

This document owns hypothesis production inside an ordinary configured Audit
Workflow: selected grounds, local proposal output, successful-Run publication
and continuation. [Common Audit documents](common-contract.md#ACT-R16) own Task
and result semantics. [Workflow material sets](../configuration/workflows.md#WFL-R96)
and [ArtifactStore](../artifacts/artifact-store.md#ART-R143) own exact input
selection, authorization, binding and retention. [Findings](../findings/findings.md)
own problem records and their reader snapshots.

## Model

A hypothesis is an assertion with scope and explanatory grounds. Its optional
`sources` are exact retained Artifact descriptors. Its `origin` identifies the
producer; sources and origin answer different questions. A proposal contains
producer-local aliases, optional parent links and optional checking work. Saving it creates an ordinary
Run output, with no immediate registry mutation.

## Requirements

**HG-R1.** Any allowed ordinary Workflow may produce hypotheses. Workflow identity,
Stage/Agent names, input names and physical output names do not confer this role.
There is no generator entity, execution mode or additional controller.

**HG-R2.** The pinned Program maps one logical `proposals` role to a required JSON
Workflow output, and one `prior-results` role to a required JSON context input.
The actual Stage graph must expose that context and one unambiguous required
output target from its Worker. The proposal tool requires these roles; context
without an output role is invalid. A binding selects at most one semantic intake
output (`proposals` or `work`). The ordinary Run materializer freezes resolved
roles in `audit-context/hypothesis-proposals`; its Run ID, exact context ref and
versionless Worker target are protocol metadata, not authored authority.

**HG-R3.** Research inputs are declared by Workflow and selected by the caller.
They may be single exact artifacts or native material sets under WFL-R96 and
ART-R143. Input names are unrestricted. The Run-local proposal context names
actual readable exact members and preserves original input identities for
cumulative accounting; duplicate source descriptors share a handle. It grants
no access to refs merely mentioned inside source content. Initial generation
requires no previous Task, result or Finding.

**HG-R4.** A declared `task-results` input is an optional native material set of
selected settled Task results. Newly settled observations take priority; spare
capacity carries the most recent previously selected observations from the last
continuation Task. Its accompanying observations retain exact
Task IDs, their Program Workflow aliases, full checked hypothesis snapshots, and
technical gaps. The alias must name a pinned binding, and a hypothesis-bound
observation requires that binding's ordinary `result` role. Several Tasks
may reference one shared exact result without merging their snapshots or charging
the material more than once. Supported,
refuted and inconclusive results all remain useful materials. The continuation
cursor accounts for new work; it does not define all research inputs. If this
input role is absent, Task history still supplies bounded trigger accounting,
without adding that history to the Workflow's research context.

**HG-R5.** Workflow may select permitted exact materials during its Run. Project
Findings discovery and Runtime-resolved exact selection use the existing reader and
selection Artifact contract. A changed revision is an explicit conflict; no
implicit latest substitution occurs. A selected snapshot is an ordinary own-Run
artifact and may be used as a ground or an optional checking input. No new live
reader, selector registry or collector is introduced.

**HG-R6.** Proposed hypotheses contain `statement`, `scope`, `grounds`, optional
`parent` under HG-R20 and optional `sources` naming available material handles. `selected_materials` maps additional
local handles to exact refs in the producer Run. Server derives scope, content
metadata and retained Audit refs. Empty/absent sources are valid; source labels
are not provenance. Persisted revision sources are full exact Audit descriptors,
separate from automatic origin. Editing authored content preserves its sources.

**HG-R7.** Model supplies bounded judgement and local aliases. Model
selected_materials_json contains closed namespace/name selectors; Runtime resolves
them from trusted/observed selections before assembly. Stored selected_materials
retain exact refs, including prior saved bindings. Nested model revision fields
are rejected. Runtime validates
content and assembles the typed proposal through `submit_hypothesis_proposals`.
It resolves configured roles, checks exact selections and uses ordinary Artifact
CAS with a private remembered base to correct local output, without a model
`expected_revision` argument. Returned artifact revisions remain visible. Repeated calls retain prior selected refs; a handle
cannot be rebound to another source. Tool success means a proposal was saved,
not a hypothesis published. Model never assigns persisted IDs/revisions/origin.
The tool declares its JSON-encoded object/array arguments explicitly. Authored
assertion `scope` is a required mapping with string values, separate from
Server-derived Artifact scope. Recognized schema-shape failures may identify
one declared field and expected/actual JSON type through TLS-R42, with static
placeholders for supplied map keys. Missing fields omit actual type. Projection
examines at most128 direct failures from the owning proposals schema branch.
Unrecognized/deeper schema failures and unclassified content/authority failures
keep the bounded generic error. Already-classified `ToolInputError` failures
retain their existing owner's safe Runtime-authored correction message.
Malformed JSON in `hypotheses_json`, `work_json` or `selected_materials_json`
identifies that declared argument and its expected encoded object/array. Syntax
errors include bounded line/column numbers; duplicate object keys and non-standard
constants have static correction messages. The response directs an explicit
corrected tool call, without narrating the repair. It never echoes supplied
keys, values, fragments or native parser exception text. Strict rejection,
ordinary failed-call accounting and the existing explicit correction/CAS path
remain unchanged; no automatic retry, argument repair or relaxed parser is added.
No supplied alias, value, native validation text or parser message enters the
diagnostic. Every rejection remains one failed ordinary call before writes;
correction is another explicit call through the same strict validator and CAS.

**HG-R8.** Only a successful producer Run permits semantic intake. The common
accepting owner validates the complete batch, assigns deterministic hypothesis
IDs, first revisions, origin and optional checking associations, and commits
hypotheses, Tasks, source links and progress with the existing Task receipt.
Hypotheses-only, allowed work-only and explicit empty decisions are valid.
Malformed/missing output is invalid. Failed/cancelled Run diagnostics may be
collected as ordinary materials but publish no hypotheses or checking Tasks.

**HG-R9.** Input handles and additional own-Run refs use one accepting path.
Server resolves exact metadata and authority again before accepting any domain
membership. Foreign scope, hidden material, missing/versionless refs and
incompatible inputs reject the whole batch. System context and proposal output
cannot be selected as research grounds. Input refs selected explicitly must
match the trusted research inputs. Embedded JSON refs never grant access.

**HG-R10.** Optional checking work names an allowed Workflow, objective, optional
local or pinned hypothesis alias, and permitted input handles. Server binds the
full exact assertion automatically. System inputs cannot be overwritten. A
proposal input handle selects one individual readable material. For a target
Workflow input with `materialSet: true`, Server checks the selected member's
media type, retains it through the ordinary Artifact authority/lineage path,
and constructs a native singleton material-set descriptor. The selected bytes
are never interpreted as an implicit descriptor or recursively expanded. Other
proposal inputs remain singletons; manual, initial and deterministic
prepared-work selections retain their explicit native-descriptor contract.
A producer response cannot invoke another proposal producer; further work remains
ordinary accepted Tasks dispatched by existing RunService and Scheduler.
Within one proposal batch, the canonical tuple of workflow alias, objective,
input handles (omitted means empty), and assertion must be distinct. Local
hypothesis aliases resolve to their complete authored content; pinned aliases
retain their identity. Work keys do not distinguish otherwise identical checks.
Runtime explains the rejection before publication; Server rejects the whole
batch before membership admission. Separate batches and changed conditions,
objectives or inputs remain permitted; this is not semantic deduplication.

**HG-R11.** All original inputs and explicit in-Run selections share LIM-ART-14.
Distinct descriptors count cumulatively across sets, singletons, aliases and
proposal corrections. Complete hypothesis documents and combined hypothesis/Task
mutations independently obey LIM-ACT-1/2; system context obeys LIM-ACT-3. Source
payloads remain ordinary artifacts, without repackaging or recursive expansion.
Accepted grounds use existing Audit artifact links and evidence-byte accounting;
shared retained revisions are charged once.
Project-to-Audit retention preserves original scoped exact identity through
ordinary Artifact lineage. A source selected both in a set and as a singleton
uses that same identity for continuation planning, Run preparation and proposal
input sources; independent sources with equal content remain distinct.
The shared Artifact operation checks initial and additional own-Run selections
against that budget. Context builders add domain fields to its prepared exact
descriptors; they do not re-read sets, infer origins from local names or rebuild
the selected-material budget.

**HG-R12.** A hypothesis is not a Finding. A checking result records its scoped
verdict, tested conditions, limitations and exact hypothesis revision. Refuted
or inconclusive results neither create a Finding nor resolve an existing one.
Hypothesis identity belongs to Audit; Project Findings retain their own owner.
Explicit material publication does not create a second live hypothesis registry.

**HG-R13.** At the drained idle barrier, optional configured continuation precedes
normal Audit completion. It accepts one ordinary Task with a stable source
boundary and selected observation IDs, using existing receipts and claims.
Source queries use bounded indexed seeks, never hydrate whole Task history, and
leave unselected tails available. Trusted continuation Task origin excludes its
own outputs regardless of Workflow/output alias. Initial/manual proposal
producers are also excluded by their pinned semantic role or proposal tool.
Unchanged ticks and valid empty output cause no additional invocation. Available
material capacity bounds a selected prefix; zero capacity closes explicitly
with `material-budget-exhausted`. Task/Run exhaustion likewise has an explicit
stop reason. An explicit owner decision may schedule later ordinary work.
Only the selected new prefix advances the cursor. Previously retained observation
IDs are point-read only when new work exists, and use spare material/observation
capacity; they never trigger continuation or starve new observations. The accepted
Task freezes the combined IDs through its existing source field. Observations in
the materialized context are ordered by accepted Task ordinal. A bounded selection
may omit older checks and must not be presented as complete history or coverage.
The private continuation strategy is a pure decision over pinned input roles,
eligible rows and available capacity. Audit owns reads, retention, claim checks,
receipt reconciliation and admission. Only accepted work commits the boundary.
The configured Workflow continues to own proposal generation.

**HG-R14.** Invalid configuration fails before Start. Invalid source/proposal or
permanent admission failure yields a classified permanent outcome, no partial
membership, and an explicit collection gap or continuation stop. This includes
the accepting service's own invalid-request errors. Storage conflicts retain
existing bounded retries and stable identity. Ambiguous acknowledgement is
reconciled through the existing receipt before reading producer context/sources;
source disappearance after commit does not regenerate or duplicate work.
Timeouts retain their owning operation/Run/model deadline.

**HG-R15.** Pause prohibits new dispatch, retains accepted continuation and lets
admitted work finish collection. Resume uses the same Task/Run identities and
exact inputs. Cancel/deletion bars semantic intake under the existing Project/
Audit owner fence, while allowing ordinary output collection. Accepted grounds
are held by ordinary frozen Audit bindings and survive producer Run deletion.
Audit purge removes its registry and holds. Explicit Project publications and
Project Finding evidence keep their existing independent retention.
Common Task admission retains every exact selected set member before accepting
the Task, as well as its JSON descriptor. Run creation is not the first hold:
source history maintenance during Pause must preserve the accepted selection.

**HG-R16.** Projections distinguish saved proposal, accepted hypothesis, planned
check, scoped result and Finding. Accepted hypotheses expose origin, grounds and
exact source descriptors; Tasks/results expose the exact checked revision.
Rejected intake exposes a gap and budget exhaustion a reason, without new
mutable intermediate entity states. Methodology belongs in instructions/Skills;
Server checks structure and authority, not truth or semantic deduplication.

**HG-R17.** A producer may select `read_hypothesis_results` from
`audit-proposals@1` (ordinary) or `audit-proposals@2` (opt-in qualification).
The Runtime resolves the configured exact proposal context and returns all selected
observations in one no-argument overview under LIM-ACT-9. For a result it reads the ordinary exact artifact,
checks digest, size, media type and revision, decodes the common result schema,
and requires exactly one member for the observed Task and exact hypothesis
revision in the original Audit. Exploration requires no hypothesis association.
It returns the accepted model judgment as bounded excerpts of rationale, tested
conditions and limitations, with explicit truncated-field indicators and an exact
`inputName` for full reads through `read_input`. Bind `material/<key>` to the
trusted exact ref after successful rendering. Keep at most the 32 frozen
observations during this invocation and reject rebinding. It neither synthesizes a verdict
nor reconciles contradictory conditions. Technical gaps remain separate, including
when a failed execution retained a conclusion. A gap without a result has no model
judgment. The read creates no result, proposal or hypothesis; invalid exact bytes
or mismatched membership return a bounded error, never a partial invented judgment.
The trusted observation Workflow binding determines whether a material is a
checking result. Other ordinary research artifacts keep their exact selector with
no judgment, even if their payload labels itself as a result; this reader does not
interpret their provider-specific formats.
Native Artifact transport errors keep their existing classifications. Result
parsing and digest work run off the event loop; repeated shared material within
one overview is decoded once; only compact projections are cached. The existing selected-version owner pins returned
selectors. History is always identified as bounded and refers only to the frozen context,
never a live Audit collection. Full details use the exact assigned input name.

For each selected check, the same observation query may project up to 32
input forks from its exact Run. Only a direct project or user revision,
including one retained Audit input edge, qualifies. Ignore material-set
containers. An unambiguous exact evidence copy may identify the same input.
No latest lookup, recursive traversal, additional Artifact read or new hold
is allowed. Missing or deleted links remain unknown. Server freezes optional
`direct_inputs` in the existing context, keyed by assigned or retained material
handle (SHA-256 of the JCS exact descriptor). Each entry has a context-local
binding label for scope kind, owner, namespace and name, a revision label
for the exact descriptor and its original immutable creation time in Unix
microseconds. At most 32 labels of each kind per context and 32 keys per
observation. A key or revision bound inconsistently invalidates the context.

Runtime intersects those candidates with the verified member's direct
`evidence` only. It displays distinct local revision handles as `grounds`
and marks `earlier_revision` only for rows citing a strictly earlier creation
time than another selected citation of that binding. Ties prove no order.
Equal content, free text, hypothesis grounds and shared result membership
cannot establish a link. Neither grouping nor ordering changes any judgment,
gap, selection, input name or budget. Drop optional hints as a unit before
exceeding the context or overview byte limit.

Only the Workflow's pinned AgentTemplate toolset version selects the
presentation. Both versions use the same zero-argument read, proposal
submission, authority, frozen observations, source revisions and input names.
No model flag, prose, Stage transition or scheduler action controls this.
Version 2 considers the first selected row with measured clipping of
`limitations` or `tested_conditions`, preferring limitations within that row.
Frozen observation order takes precedence over document or member order.
During the verified decode, retain at most one bounded candidate. A previously
examined later row cannot displace an earlier clip, including an overflow.

Replace that one field with its full list and remove only its own marker
when the change fits LIM-ACT-9. Measure the net difference in canonical
UTF-8 JSON, including escaping, list delimiters and marker removal, against
the ordinary overview after its independent hint budget check. Otherwise
keep the ordinary view unchanged and stop. Never drop another field, hint,
gap, row or input name to make room. No additional read or model call, Task,
budget reservation, reselection or cursor advancement follows from rendering.
The ordinary selection remains available for every existing pin.

**HG-R18.** The ordinary Run creation transaction freezes `remaining_budget` in
every proposal context, under the existing Audit/claim row locks. It contains
remaining `tasks` (including iteration capacity), `hypotheses`,
`hypothesis_revisions`, `hypothesis_bytes` and `submitted_runs`. Accepted Tasks,
including the producer itself, and all reserved Run attempts are already
charged. This constant-size snapshot reads existing counters, not history.
The existing no-argument result overview also returns it before new generation.
Runtime rejects a package with more checking/supporting Tasks or new hypotheses
than its snapshot's Task or hypothesis/revision capacity, before saving output;
the common Server validator checks the same necessary condition. It returns a
bounded field-level correction using only Server-derived counts. No automatic
truncation, splitting or new reservation occurs. Empty and hypothesis-only
decisions remain valid within capacity.
The snapshot is not a live reservation: other accepted work may consume capacity.
Remaining Run attempts cannot be converted to a Task count because batching and
retries differ. Hypothesis bytes describe the cumulative durable remainder;
Runtime cannot promise final size before Server-assigned identity, provenance
and retained sources are assembled. Existing complete-document byte limits
still apply locally; atomic intake rechecks all current cumulative limits and
rolls back the entire package on rejection. Existing acceptance receipts are
reconciled before context reads. A missing/malformed snapshot is invalid, with
no legacy reader or model-authored budget override.

**HG-R19.** Audit and the [offline Python adapter](../../../tools/strategyreplay/README.md)
must use the same stateless decision under HG-R13. The gate checks for new
rows before Task and Run capacity, ahead of material preparation. Selection
rechecks the gate and takes only the results-role flag, ordered new and
previous rows (Task ID, ordinal, exact result and/or gap), occupied exact
descriptors and charged set documents. A fresh material budget accounts for
even an empty required result set. The first new row that does not fit ends
the prefix. IDs follow ordinal order and materials retain first selection
order. Without the results role, only new IDs contribute to the acceptance key
and no observation IDs are retained. The local process binds each decision
to the digest of its canonical versioned request under LIM-ACT-3/7. Invalid
input, malformed or mismatched reply, timeout and process failure must fail
the comparison without substitution. Replay grants no access, commits no
cursor, changes no Task receipt and cannot dispatch work.

**HG-R20.** An optional proposal `parent` names exactly one hypothesis alias
in the same submission or the pinned Program. Omission normally starts a root.
The optional Program `policy.hypothesis_tree` accepts only `single_seed`.
It requires exactly one pinned seed and excludes `seed_source`. Every
proposed hypothesis then requires an explicit parent. Each local chain
must end at the sole pinned seed. An empty submission is valid. The tool
returns a correctable parent error before saving an incomplete package.
The authoritative decoder checks the same constraint against the frozen
Program. Storage rejects any other new root, including a manual creation,
without changing the Audit, adding rows or committing a receipt. Existing
revision and replay rules apply. This explicit policy avoids guessing
ancestry from aliases or assigning a parent the author did not choose.
Use an unconstrained Program when independent roots are intended.
Local names are scoped to one producer. References may precede their targets.
Runtime and Server reject collisions, missing targets, self-links, cycles,
nulls and caller-supplied identity objects before admission. Validation walks
the bounded alias graph without following prior documents. An invalid link
rejects the whole submission under HG-R14.

Server resolves the alias to the original accepted `{id, revision}` in this
Audit. Local and pinned definitions both refer to revision 1. Only a
Run-origin document can carry this optional field. The store verifies local
membership and looks up external fixed roots in one bounded same-Audit query
within the existing transaction. Replays, edits and edits with checking work
preserve the exact link. No new retention owner, independent receipt or
recursive publication is created. Existing content and mutation byte limits
include the new fields.

The link records how a candidate arose. It never grants access, adds evidence,
copies a verdict or refutes a descendant. A hypothesis can correct its parent.
The Audit ordinal is a stable display number assigned at admission. Concurrent
producers cannot predict it. A reference to an arbitrary prior revision outside
the pinned Program or current proposal would require separate evidence of the
visible input and revision. Such references are outside this contract.

## Interfaces

The common [Audit JSON schema](../../../api/audit/v1/contract.schema.json) owns
`proposals`, `proposal_context`, `proposal_binding` and `hypothesis` shapes.
The [public API](../../../api/openapi/contractor-public-v1.yaml) exposes accepted
hypothesis revisions and ordinary material publication. Sources use the common
[material descriptor](../../../api/v1alpha1/material-set.schema.json).

## Limits, failures and errors

[Limits](../platform/limits.md) LIM-ART-14, LIM-ACT-1/2/3/7 and the pinned Audit
budgets apply together. [Failure model](../platform/failure-model.md) and
[error registry](../platform/errors.md) own stable classifications, including
`audit_document_invalid`, invalid input and `storage_transaction_conflict`.

## Boundary decisions

Ordinary exact bindings avoid copying selected payloads into a new archive;
reconsider packaging only for a concrete offline/export consumer. Publication
after Run success keeps cancellation and atomic membership under the existing
owner; reconsider immediate writes only for a concrete dependency inside Run.
Explicit grounds plus separate origin preserve verifiable material links without
a knowledge graph. Existing readers cover in-Run selections; a universal reader,
new registry, receipt, lease or controller has no caller here.
