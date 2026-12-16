# Server operations

Requirement prefix: `SOP` · [Specification index](../README.md)

A Server operation is a deterministic Stage execution path. Operation modules
adapt declared inputs, arguments and outputs; their domain modules own algorithms
and mutations. Scheduler invokes operations directly. Planner and Runtime Worker
execution do not participate in this path.

**SOP-R1.** A compiled Stage selects exactly one of `planner` or `operation`.
An authored [Workflow call](../configuration/workflows.md#WFL-R106) expands
to ordinary Stages before execution. An operation
contains an exact registered `ref` and an `arguments` map using the common
literal/parameter binding grammar. Its `context`, `result`, Workflow output
mappings and transitions use the ordinary Stage contracts. Arbitrary module paths,
commands, unknown operations, Worker bindings, model settings, instructions,
workspace and shared Worker sessions are rejected.

**SOP-R2.** Stage context resolution pins exact current-Run artifacts before
execution through existing Artifact mechanisms. Scheduler binds arguments from
the immutable Run parameters and configuration. An operation receives only its
Run/Stage identity, current Scheduler claim, deadline, resolved arguments, declared
exact inputs and output bindings. For rebase and apply the operation resolves
the source Run output under SOP-R26. Configuration cannot select a foreign
owner or arbitrary artifact scope.

Dispatch and the locked Stage checks for Artifact transformations and OpenAPI
work preparation use the same binding rules. Only declared literal and parameter
sources supply arguments. Resolve defaults and parse modes from the pinned
configuration. Before publication the operation independently reconstructs
the argument map from the locked Stage and its saved parameters. Reject any
mismatch. An Artifact input stays in its own exact slot.

**SOP-R3.** Scheduler admits and starts an operation through the existing Stage
state machine and Run claim. It allocates no Runtime, creates no Planner session,
calls no model and records no synthetic Worker or Planner execution. Operations
consume the existing model-free Stage lane and admitted Stage deadline.

**SOP-R4.** `internal/operations` owns dispatch and the common call contract.
Per-operation modules adapt calls to domain services; application composition
registers modules. Scheduler contains no operation-name or artifact-format
branches. Artifact reads, publication, retention and accounting remain owned by
ArtifactStore. Domain services own their classified mutations and common receipts.

The build projects exact references, authoring guidance and slot shapes into
the public schema and Node Studio. The projection must match the installed
modules and their contracts in both directions. It grants no execution
authority. Studio can use this fixed set offline. Revisit discovery if
installations can load different operation sets independently of the build.

**SOP-R45.** A Server operation exposes a bounded deterministic capability
over declared inputs. Its contract defines input authority, validation,
output bindings, failure outcomes and permitted writes independently of a
particular task, prompt or experiment. The Workflow selects strategy, order
and transitions. Workers interpret ambiguous material or formulate rules.
Server code validates and applies explicit rules, owns structural identities
and revisions, and enforces domain invariants through the owning module.

Require an actual Workflow and a reader for its result. Reuse an existing
operation when bindings or composition suffice. A second consumer is not
required. Preserve equivalent validation in standalone and expanded calls.
Before removing a reference check installed Workflows and retained snapshots
under [CAT-R78](../configuration/catalog.md). A retained lock digest reserves
an identity and does not provide an executor.

**SOP-R5.** A call finishes synchronously under Stage cancellation/deadline; no
operation work survives its return. Domain writes verify the current Run claim,
Stage execution and lifecycle in the same transaction. Cancellation, claim loss
or Project deletion prevents later writes. Existing Scheduler cleanup and terminal
transitions settle the Stage without allocation cleanup or Planner recovery.

**SOP-R6.** Successful operations return the common bounded Stage result with
exact declared outputs. Scheduler validates the result and accepts it through the
ordinary finalization/output progression. The shared Stage result contract lives
outside Planner so both execution paths use one definition.

**SOP-R7.** Recovery may execute the same interrupted call with unchanged exact
inputs, arguments, Stage identity and output bindings. Side effects reconcile
through the domain's existing keyed mutation owner or ordinary Artifact natural
identity; no operation journal, receipt table, claim or independent retry clock
is introduced. A lost acknowledgement must not repeat an accepted mutation.

**SOP-R8.** Invalid input and domain conflicts are permanent operation outcomes.
Storage unavailability retains its existing classification; retries preserve
original intent and the remaining Stage deadline. An unavailable exact artifact
never resolves to latest or is recreated from cached bytes. Operations are bounded
by their domain's bytes, rows and computation limits plus the shared Stage result
limits; a registry entry alone does not authorize unbounded work.

**SOP-R9.** A failed operation Stage ends with an interrupted StageTermination
that carries the operation's own classified failure, or one of these codes:
`server_operation_unavailable` — the Server has no operation execution;
non-retryable; `invalid_request` — the arguments cannot be bound from the Run
parameters; non-retryable; `server_operation_timeout` — a deadline inside the
operation expired before the Stage deadline; retryable;
`server_operation_failed` — any other failure; retryable only for a transient
database failure; and `stage_deadline_exceeded`
([SCH-R184](scheduler.md)) once the Stage deadline has passed.

The Workflow form is explicit:

```yaml
stages:
  join-api:
    operation:
      ref: sitemap-reconcile@1
      arguments:
        origin: {source: parameter, name: api_origin}
        contract: {source: literal, value: public-api}
    context:
      artifacts:
        openapi: {namespace: inputs, name: openapi, required: true}
        sitemap: {namespace: inputs, name: sitemap, required: true}
    result:
      artifacts:
        sitemap:
          required: true
          mediaTypes: [application/vnd.contractor.project-sitemap+json]
          from: {namespace: join-api, name: sitemap}
    on:
      succeeded: {succeed: {}}
      failed: {fail: {}}
      interrupted: {fail: {}}
```

The complete Workflow declares the input slots and `api_origin` parameter.
Use `sitemap-apply@1` for explicit live publication. With
`result: {artifacts: {}}` either operation returns only its bounded Stage summary;
no map or report copy is created. Declared outputs may be mapped to ordinary
Workflow outputs or selected by subsequent Stage context. The concrete operation
contracts are [SMT-R26](../artifacts/project-sitemap.md) through
[SMT-R30](../artifacts/project-sitemap.md).

**SOP-R10.** `openapi-prepare-work@1` reads the exact `openapi` input. Bind
the strings `workflow` (checking alias), `selection` (`operations` or
`scan-requests`) and `max_items` (canonical positive decimal within LIM-ACT-5).
Operation selection uses the OpenAPI domain parser and resolver. For
`scan-requests`, supply ordinary string parameters and optionally the exact
JSON input `request_values` under [ASC-R95](../audits/scans.md).
Source archives retain their owning
source-format validation. Conditions, independent operation keys/order and gaps
are preserved; this Stage performs no target activity or Audit mutation.

The required JSON `work` output follows [ACT-R13](../audits/common-contract.md).
Its common encoder accepts normalized selections and gap descriptions in
producer order. The format adapter alone selects the source fields and
bindings. Encoding never authorizes access to a material.
Per-operation JSON material and needed original inputs are selected by exact
descriptors. No task ZIP, Round, execution manifest, model, Runtime allocation
or second inventory/admission mechanism is constructed. Domain computation runs
outside database row locks. Each ordinary content-named material publication
checks Project/Run/Stage/claim ownership in its transaction; the declared list is
published only after its complete content passes validation. Identical ordinary
bindings reconcile their original exact versions; collisions fail permanently.
Interrupted intermediate material remains owner-local and normally purgeable.
The existing Stage deadline/cancellation owns all work; no new journal, receipt
or cleanup controller is introduced (FAIL-ACT-2, LIFE-ACT-2).


**SOP-R11.** `publish-findings@1` binds either exactly `candidates` and `evidence`
current-Run context inputs, or one exact `materials` input containing a flat
common material set with at most 16 candidate/evidence pairs. It accepts no
arguments and declares no Artifact outputs. Every selected envelope is validated
before the first mutation; the live claim and exact selection are fenced for
each item. The Finding
owner consumes the normalized contract under FND-R232/R233/R234. The operation
returns bounded JSON counts and source/Finding references in its ordinary Stage
summary. Complete domain detail uses the existing paginated Finding/source
readers. Scanner reports remain on their concrete Run.

**SOP-R12.** `memory-snapshot@1` has no context inputs and exactly one required
JSON output named `snapshot`, from an ordinary non-reserved binding. It binds
exactly `namespace` and `notes` using existing string literal/parameter bindings
(without a parser). Memory owns selection, canonical note decoding, bounds and
snapshot reconciliation under MEM-R100 through MEM-R103. The operation adapter
binds current Run/Stage/claim; the Project owner fences an attached Project's
lifecycle before the Run/Stage lock. This narrow explicit read of logical Memory
names does not permit reserved refs in StageContext or ordinary Artifact tools.
Its result contains the exact ordinary output and a count-only summary. No new
endpoint, receipt, allocation, Planner session or model is introduced.

**SOP-R13.** `artifact-copy@1` takes no arguments, exactly one required context
artifact named `source` and exactly one required result named `copied` with an
ordinary explicit binding. Both bindings exclude model-hidden artifacts. It
forks the exact pinned source in the current Run through ArtifactStore, retaining
its bytes and media type without a payload round trip, Runtime allocation or
model call. The source artifact byte ceiling bounds the operation. It uses the
ordinary input-fork lineage and natural replay, so replay after a lost reply
returns the same exact target without appending a revision, including after the
source head advances. A foreign source/output, stale claim or closing Project
cannot publish. Destination collisions are permanent domain conflicts; transient
storage errors retain their ordinary classification. Run retention, publication
and deletion own the copy's lifecycle.

The artifact-copy Workflow uses this operation because exact byte transfer is
ArtifactStore's responsibility. A Worker remains appropriate when the result is
newly authored analysis, and publishes that text through its selected text writer.
A new Worker-visible copy API or independent copy receipt is not required. Reopen
this boundary only if an actual caller cannot express its source and destination
through ordinary Stage bindings.

## Document and artifact transformations

**SOP-R14.** The operations in this table take ordinary visible exact Stage
inputs, except for the parameter-only prelude in SOP-R38. Arguments are empty
except for the document parameters in SOP-R26, literal strategy in SOP-R29,
policy in SOP-R37 and SOP-R43, private input in SOP-R38, manifest mode in SOP-R39
and the owner-selected format in SOP-R47.
Results are required except under SOP-R47, use the media types below and
have distinct explicit bindings. The Server verifies input selection, result
bindings, operation and claim against the persisted Stage. It calculates results
outside write transactions. The operation publishes its complete output set in a
single fenced transaction under SOP-R5–R9. An identical existing binding must
verify against the exact stored bytes, media and size on replay. A different
binding conflicts permanently. Invalid content, incompatible formats, incomplete
input sets and work beyond [LIM-SOP-1 through LIM-SOP-13](../platform/limits.md)
fail permanently. Outputs use ordinary Run
retention and publication. A reference inside a document conveys no authority. See SOP-R24 for the
Run-local diagnostic on an unsuccessful comparison.
See [FAIL-SOP-1](../platform/failure-model.md) for recovery outcomes.

| Operation | Exact inputs | Results |
| --- | --- | --- |
| `openapi-diff@1` | `before` (optional), `after` OpenAPI documents | JSON `diff`, Markdown `report` |
| `source-diff@1` | `before`, `after` source ZIPs | JSON `diff`, unified text `patch` |
| `artifact-manifest@1` | Named artifacts | JSON `manifest` |
| `manifest-check@1` | JSON `manifest` binding and required named files | Run-local JSON `report` |
| `document-validate@1` | JSON or YAML `document` | Run-local JSON `report` |
| `parameter-to-artifact@1` | One required string parameter | Run-local JSON `handoff/collected` |
| `select-question@1` | JSON `menu` | JSON `decision` |
| `select-check@1` | JSON `proposals` | JSON `decision` |
| `select-action@1` | JSON `state` and Workflow input `source` | JSON `decision` |
| `apply-action-result@1` | JSON `state`, Workflow `source` and either `decision` and `result` or `tree`, Project `selection` and `comparison` | JSON `state` |
| `registry-snapshot@1` | Project JSON input `selection` | JSON `registry` |
| `evaluate-rules@1` | JSON `registry`, `rules`, `menu` and either a mandatory `vocabulary` or no such slot | JSON `tree` with a typed table or a Run-local binary result |
| `compare-predictions@1` | JSON `tree` and Project JSON input `selection`, or JSON `state` alone | JSON `comparison` |
| `resolve-observations@1` | JSON `tree`, Project input `selection` | JSON `facts`, `evidence` |
| `rank-candidates@1` | JSON `tree`, `facts`, `evidence` | JSON `frontier` |
| `record-observation@1` | JSON `proposals`, `decision`, `measurement` | JSON `proposals` |
| `artifact-text-diff@1` | `before` (optional), `after` UTF-8 documents | Unified text `patch` |
| `json-merge@1` | `base`, `left`, `right` JSON objects | Merged JSON `document` |
| `document-merge@2` | `base`, `left`, `right` documents of one type | `document` and JSON `report` on success, Run-local `report` only on conflict |
| `document-compose@3` | Named Markdown sections or a verified `materials` input set | Markdown `document` |
| `material-set-merge@1` | `left`, `right` from distinct declared material-set inputs | JSON `materials` |
| `artifact-archive@1` | Named artifacts | ZIP `archive` |
| `workspace-overlay-merge@1` | `source` managed text ZIP, `left`, `right` overlay states | Canonical workspace overlay `state` |

**SOP-R47.** A direct `human-input@1` operation binds three literal strings.
The public Workflow template supplies `question`, comma-separated distinct
`options` and canonical decimal `timeout_seconds`. Validate the closed form
on publication and read ([LIM-RUN-12](../platform/limits.md)).
It has no input files or results, fails on failure or interruption and
names a single success edge. Its first call parks the admitted execution
under its claim ([SCH-R195](scheduler.md)). An already committed request
for the same execution keeps its identity and expiry. It can return success
only after a valid owner decision. No default, answer Artifact or dynamic
choice of reader is allowed.

The first reader is `openapi-diff@1` with literal `format_from` naming its
sole direct predecessor. It accepts a subset of `markdown,json,both`. Both
result slots and any mapped Workflow outputs must be optional. After the
answer the reader verifies the exact source transition, Run and target
attempt lineage, reads the protected choice, computes the comparison as
in SOP-R15 and atomically publishes just `report`, just `diff` or both.
The output formats reveal the effect of this decision. Without that argument
both results remain mandatory. Reusing the existing comparison preserves
its input and replay checks. Revisit the set of consumers when a new one
can enforce the same authority and explicit input contract.

**SOP-R15.** OpenAPI comparison uses the same bounded parser and resolver as
SOP-R10 on single documents. Match method and literal path across revisions,
compare resolved records including operation IDs, and preserve resolution gaps.
The existing inventory key includes the whole document digest and stays local
to that inventory. The output describes operation changes. No compatibility
verdict follows. With no before document, record that comparison is unavailable
and leave the change lists empty.

**SOP-R16.** Source comparison reads ordinary regular files from each archive
in memory under the relative path rules. Reject ambiguous paths, unsupported
members and oversized expansions. Compare file contents by path, reporting
added, removed and modified files with applicable digests in sorted order.
A binary change (invalid UTF-8 or NUL) appears only in JSON. Text comparison
emits a deterministic zero-context replacement hunk between shared whole-line
boundaries, including missing-final-newline markers. Added and deleted empty
files have explicit Git mode records with the regular-file default 100644.
Source comparison does not track mode changes. Equal texts give an empty patch. An
absent text baseline gives a comment stating that no baseline was selected.

**SOP-R17.** Retired. Exported Audit reports remain governed by
[REV-R78](../audits/review-and-reports.md).

**SOP-R18.** Named inputs require at least one mandatory slot. A
`contractor.artifact-manifest.v1` records the originating Run and each selected
slot's exact local descriptor. Both comparison modes validate every manifest
entry, including unused entries. A byte count is mandatory even for empty
files. The subset check compares each selected digest, media type and length
across Run-local forks. A mandatory manifest binding cannot be omitted.
Only an absent optional manifest gives `unverified`. A successful comparison
gives `matched`. A supplied mismatch fails. Matching
bytes do not certify the producer or accuracy of an owner-supplied manifest.
Archive output contains `manifest.json` and `artifacts/<slot>` in stable order
with fixed ZIP metadata. Composition orders sections by slot, includes a
contents list and cites each selected revision and digest. For both named
sections and verified selections, check the exact rendered byte count from
metadata before fetching any section. Include the contents, headings,
citations and line endings in the result limit.

**SOP-R19.** Material merge revalidates the two Run views and their original
member lineage under [ART-R143](../artifacts/artifact-store.md), then emits one
flat `contractor.material-set.v1` of original, distinct exact selections in
canonical order under LIM-ART-14. A later consumer independently checks its
own authority and availability. Selection alone creates no retention hold.

**SOP-R20.** Overlay merge requires the exact managed text source projection
and two canonical Runtime states of that base. Verify both base and result
digests and canonical operations. Accept identical edits and independent edits.
Reject contradictory edits to a path and file/directory or parent conflicts
without publishing a partial merge. The merged cumulative state must import
through the ordinary Runtime workspace decoder under its configured bounds.

**SOP-R21.** For `document-merge@2` the caller identifies the common ancestor
`base` and two full versions `left` and `right`. The Server uses those exact
selections without inferring ancestry from names or history. All three must
be UTF-8 without NUL and share a media type declared for the result. The
result slot accepts a nonempty subset of `text/markdown`, `text/plain`,
`text/vnd.likec4`, `application/yaml` and `application/json`. Check sizes and
types before reading content. Apply [LIM-SOP-3](../platform/limits.md) even
when choosing an unchanged document directly, skipping only the edit search
when the two versions agree or one equals the base.

**SOP-R22.** Compare whole lines including line endings and the presence of a final LF.
Preserve unchanged bytes, take independent edits and include identical edits
once. An insertion at a replacement boundary is independent. Incompatible
overlapping edits, distinct insertions at one boundary, ambiguous forward
and reverse merge results or concatenating an unterminated line with another
line end the Stage with permanent `conflict`. The error message gives the base
location when known and omits input text. Only the separate review report
under SOP-R25 may include excerpts. Emit no partial document or conflict
markers.
Malformed inputs and budget exhaustion fail with `invalid_request`.

**SOP-R23.** The shipped `document-merge@2` Workflow compares `left` with the merged document using
`artifact-text-diff@1`. Its outputs are `merged_document`, `merge_report` and `merge_patch`.
A clean textual merge gives no schema or domain-validity guarantee. For
Project Runs the caller selects exact revisions under [PRJ-R23](../artifacts/projects.md).
Automatic publication remains create-only under [PRJ-R53](../artifacts/projects.md).
Adopting the result over a shared version requires a separate conditional
write against the reviewed revision. A stale write requires a fresh decision.

### Review, rebase and adoption

| Operation | Exact selection | Successful operation result | Permanent conflict |
| --- | --- | --- | --- |
| `document-merge@2` | `base`, `left` and `right` in this Run | `document` and `report` | Run-local edit report |
| `document-rebase@1` | `current` plus the source output and its original Project input | `document` and `report` | Run-local edit report |
| `document-apply@1` | `current` plus the reviewed output based on that revision | `report` and a new Project revision | No replacement or report |

The shipped merge and rebase Workflows compute the patch in a subsequent
`artifact-text-diff@1` Stage. A content conflict bypasses that Stage.
The [Project example](../artifacts/projects.md#reviewing-a-shared-document)
shows why apply is a separate decision.

**SOP-R24.** `document-merge@2` uses the line and type rules of SOP-R21–R22.
It adds a required JSON `report`. On success the shipped Workflow returns
`merge_report`, `merged_document` and `merge_patch`. On incompatible edits,
the operation commits only the Run-local report at the declared Stage binding,
then returns permanent `conflict`. No StageResult is accepted and no partial
document, patch or Workflow output is bound. The shipped Stage uses
`merge/report` and `on.conflict: {fail: {}}`. A custom handler can select the
report under [WFL-R100](../configuration/workflows.md). Invalid inputs,
exhausted budgets and binding collisions do not select this handler.

**SOP-R25.** The `contractor.document-review.v1` report has `status` of
`clean` or `conflict`, exact `base`, `left` and `right` descriptors,
`conflictCount` and bounded `conflicts` ([LIM-SOP-4](../platform/limits.md)).
Merge uses Run-local descriptors. Rebase identifies Project base and left,
and `sourceRun` for the right output. Each `overlap` includes both edits.
Each side uses one-based `startLine` in the base, `deleteLines` (zero for
insertion), `insertLines`, UTF-8 replacement `text` and `truncated`.
For `ambiguous_alignment` or `unterminated_line` show both documents as
whole-document replacements because a unique conflicting edit is unavailable.
Only this artifact may contain excerpts. Error messages and summaries
carry no input text. The count includes omitted conflict pairs.

**SOP-R26.** `document-rebase@1` and `document-apply@1` require an ordinary
Project Run, a single exact `current` context input from its original
`inputs` fork and four string parameter bindings. `source_run`, `source_output`
and `source_revision` name one exact frozen `outputs/<slot>` revision of an
ordinary successful Run of the same owner and Project. `base_input` selects
an original source Run input slot and can default to the empty string.
Validate bindings against the persisted Stage and source ownership before
reading the output. Require `projectMaterial: true` for the named output
in the source Run’s pinned Workflow. Reject a missing or ineligible slot
with permanent `invalid_request` before reading source metadata or writing
any artifact. The target is the original Project binding of `current`.
Reject edited working copies, reserved or hidden targets and cross-Project
references. From the producer's original input forks select only that same
Project binding, restricted to the named slot when supplied. Require one
distinct revision, collapsing duplicates. Reject absent or ambiguous
ancestry. No artifact body, user-supplied scope or history search grants
authority. The fork proves an input was selected, not how the producer used it.

**SOP-R27.** After SOP-R26, rebase compares the exact retained Project ancestor, selected
Project revision and proposed Run output as base, left and right under
SOP-R24–R25. Check all three descriptor sizes and types before payload
reads and revalidate the selection before publication. The shipped Workflow
returns `rebased_document`, `rebase_report` and `rebase_patch` relative to
`current`, or leaves only `rebase/report` on conflict. It never advances
the selected shared binding.

**SOP-R28.** After SOP-R26, apply requires the selected ancestor, the `current` fork's
original revision and the actual mutable Project head to agree. Check type,
size and proposed document text under SOP-R21. Atomically replace by exact
CAS under [ART-R99](../artifacts/artifact-store.md), create the Run-local
`contractor.document-apply.v1` report with `sourceRun`, exact `source`,
`previous` and `published` references, and claim the Project keyed mutation
for this Stage execution. Replay verifies the same intent excluding the
renewable claim and reads the original exact report even if the head moved.
The shipped Workflow returns `apply_report`. Stale application returns
permanent `conflict` without changes or an edit report. A committed adoption
survives later cancellation, failed Workflow progression and source deletion.
Ordinary revision retention and Project receipt cleanup apply.

## Choosing a proposed observation

**SOP-R29.** `select-check@1` compares predictions for one fixed pool.
The Workflow pins exactly one literal string `strategy` from the list below.
The ordinary Stage consumes `proposals` and publishes `decision`, both
`application/json`. Check type and [LIM-SOP-5](../platform/limits.md) before
reading the payload. Apply SOP-R14 to failure, publication and replay.

The input is one strict UTF-8 object with exactly these non-null members.

- `schema` equals `contractor.research.proposals.v1`.
- `hypotheses` is an ordered array of unique IDs. All IDs in this contract
  match `[A-Za-z_][A-Za-z0-9_]{0,47}` in full.
- `observations` is an array of objects with `id`, `predictions` and integer
  `observed`. Predictions are an array of integers, one per hypothesis in order.
  A repeated observation ID identifies the same underlying observation.
  Count identical copies once and reject inconsistent copies.
- `checks` is an ordered array of objects with only `id` and `predictions`
  in the same format. Check IDs must be unique and unobserved.

Output `schema` is `contractor.research.decision.v1`. Echo `strategy` and
return `rank` as an array of `id` and `disagreements` objects sorted by
ascending count of distinct contradicted observations, then ASCII ID.
This order breaks ties for selecting a check only. It conveys no confidence
or acceptance decision. Ignore checks predicting a single common outcome.
With no checks return `kind` of `stop` and `reason` of `exhausted`. If all
are ignored use `no_discriminator`. Omit `choice` for both stops.
Otherwise return `kind` of `observe`, the selected ID as `choice` and the
following `reason`. Prefer earlier submitted checks on equal scores.

- `explore_verify` prefers separating the first two ranked hypotheses,
  falling back to the first useful check. Reason `verify_top_two`.
- `discrimination` maximizes separated pairs among hypotheses no worse than
  second place, then across the full pool. Reason `separate_contenders`.
- `falsification` maximizes the number of rivals agreeing on a single outcome
  different from the first hypothesis, then all rivals differing from it.
  Reason `challenge_leader`.
- `adaptive` uses falsification with a unique leader and discrimination
  otherwise. Use the corresponding reason.

Only the proposal producer interprets its source. The selector has no answer
table, execution authority or model. The downstream consumer must validate
the ID against its own allowed experiments before making an observation.
A new selection requires a new Stage with explicitly bound evidence.


### Appending a selected observation

**SOP-R30.** `record-observation@1` takes no arguments and three required exact
`application/json` inputs: `proposals`, `decision` and `measurement`. Its single
required JSON result is `proposals`. All four documents obey LIM-SOP-5, with
metadata/type checks before payload reads and the ordinary publication/failure
rules of SOP-R14.

The measurement is a closed object with `schema` equal to
`contractor.research.measurement.v1`, `id` equal to the selected offered check
and integer `observed` from 0 to 1,000,000 inclusive. Zero is a value. No aliases,
extra fields, nulls, floats, booleans or duplicate object members are accepted.
The producer owns interpretation and execution of that check. Server does not
parse provider output or know F01 input codes.

Validate the proposal through SOP-R29 and recompute the declared selection
strategy to verify the complete decision, including rank, reason and chosen ID.
Only an `observe` decision with remaining observation capacity is admissible.
A Workflow must handle `stop` before dispatching measurement; this operation
rejects a stop and publishes no observation. Append the actual value with the
original selected prediction vector, remove only that check and retain all
previous rows and remaining checks. Validate the resulting proposal and its
byte bound before publication. This transformation does not accept a hypothesis,
calibrate confidence or infer independent evidence. Existing exact output
receipts make replay byte-identical; changed inputs and stale claims cannot
append another observation to an accepted output.

## Prioritizing branches of a research tree

**SOP-R31.** `rank-candidates@1` takes no arguments. Bind three exact
`application/json` artifacts `tree`, `facts` and `evidence`. The only required
result is `frontier` of the same type. Check all descriptors before payload
reads and apply [LIM-SOP-6](../platform/limits.md). Apply SOP-R14 to publication,
claim checks, cancellation and replay. Invalid input fails with `invalid_request`
and publishes nothing. A valid empty pool is a successful decision to expand.

All objects are closed, strict UTF-8 JSON with no duplicate keys or nulls.
Members are required except `parent`. IDs follow SOP-R29. Binary values are
integers 0 and 1. The producer owns the normalized tree, the reliability
assumptions, the provenance of each question and the basis for treating a fact
as conclusive. Server does not read other Runs, resolve Audit IDs from text,
interpret prose, estimate error rates or establish the truth of an assertion.

### Frozen model and observations

The `tree` object has the following members.

- `schema` equals `contractor.research.tree.v1`. Integer `level` is 1–6,
  `width` is 1–4 and `targetPpm` is 1–1,000,000 inclusive.
- `nodes` lists 1–127 unique `id` values with optional `parent` naming a node
  in this tree. Exactly one node omits its parent. All nodes must reach that
  root within six edges, including unused nodes. Forward references are valid.
- `hypotheses` lists 1–64 distinct node IDs in prediction column order.
  Structural nodes need no column. A concrete ancestor can have a column
  alongside a refinement. A link records derivation only.
- `constraints` lists forecasts for confirmed facts. `sources` lists up to
  24 groups with unique `id`, integer `noisePermille` from 1 to 499, integer
  `sharedFlipPermille` from 0 to 499 and nonempty `checks` listing forecasts
  for noisy readings. A forecast has `id` and `predictions` with one binary
  value per column. There are 1–24 forecasts in total. IDs are unique across
  constraints and all groups. Any number may remain unobserved.

`facts` and `evidence` contain `schema` equal to `contractor.research.facts.v1`
and `contractor.research.evidence.v1` respectively, `treeDigest` equal to the
`sha256:` lowercase hexadecimal digest of the exact `tree` bytes, and `rows`
with 0–24 entries before deduplication. Each entry contains an `id` from the
corresponding forecast list and a binary `observed` value. Require identical
values for repeated IDs and count them once. Reject unknown or crossed IDs.
The digest binds the table to the declared forecasts. The binding alone
provides no guarantee that a producer made its predictions before observation.
The Workflow must pin the forecast table before obtaining the answers.

### Ranking and selection

Start from every column on every invocation. Exclude only a column that
disagrees with an observed constraint. Group equal predictions across the
entire table, including unanswered questions. Each remaining class has unit
prior weight regardless of aliases. For each source let p and s be the
declared noise and shared flip rates divided by 1000. Among its observed
checks let m count matches and d differences for a class. Multiply its
weight by the joint likelihood

`(1−s) × (1−p)^m × p^d + s × p^m × (1−p)^d`.

The common flip is shared across this group before independent per-question
errors. Distinct groups are assumed independent. Empty groups of observations
contribute a factor of one. Use exact integer comparisons with the common
denominators cancelled.

Assign each surviving column to the ancestor at `level` (root depth zero),
or the column itself if shallower. Only nonempty branches participate.
The support of a branch is the mass of its distinct classes divided by total
surviving class mass. A class present in two branches contributes to both
supports but only once to their union. Rank by descending unrounded support,
then ascending ASCII branch ID. Greedily activate the branch adding the
largest uncovered mass, breaking ties in rank order. Stop at `width` or when
the union covers at least `targetPpm` millionths. A fresh call can restore a
previously inactive branch from the same full tree.

The result contains `schema` equal to `contractor.research.frontier.v1`,
`treeDigest`, `kind`, `classes` (surviving class count), `coveredPpm` (union
coverage), `active` (branch IDs in activation order), `rank` and `excluded`
(sorted conflicting column IDs). Each ranked entry contains its `id`, sorted
surviving `hypotheses` and `supportPpm`. Displayed fractions are rounded down
to integer millionths. For zero classes return `kind` of `expand`, empty
`active` and `rank` and zero coverage. Otherwise return `focus`, including for
a single remaining rule. Neither outcome is an acceptance decision. The
operation does not dispatch work, change the Audit tree or authorize new
inputs. Any subsequent action requires an explicit Workflow binding.

## Preparing retained observations

**SOP-R32.** The argument-free Server operation `resolve-observations@1` binds
exact `application/json` artifacts `tree` and `selection`. It emits both
`facts` and `evidence` for SOP-R31 under SOP-R14. In a separately supplied catalog, the example
Workflow `research-frontier@2` (not shipped) passes the same tree and these exact outputs to
`rank-candidates@1`. The latter operation has no ambient registry access.

The selection must be a declared `inputs` binding whose pinned revision is
the original fork of a visible, non-reserved Project artifact in an ordinary
Run of that active Project. Check owner, Project, input lineage, claim and
Stage intent. A local upload, a changed copy or an ID in a document grants
no access. The selector identifies retained materials within this authority.
There is no discovery, mutable latest read, raw text interpretation or write
to Findings, Audit records or Memory.

Use the closed JSON rules of SOP-R31. The selection has `schema` equal to
`contractor.research.selection.v1`, `treeDigest` equal to the exact tree
digest and required array `facts`. The object `audit` is optional.

- Each `facts` entry has `receiptId` and `sourceDigest`. Select the exact
  retained Project proposal and its evidence through the Project receipt.
  Require a published informational submission under
  [FND-R210](../findings/findings.md). The common intake cannot distinguish
  `fact` from an informational `finding`. The current card, its assessment
  and a memory note cannot substitute for the selected measurement.
- When present, `audit` has `auditId`, `executionId` and a nonempty
  `evidence` array. The Audit must belong to the same owner and Project.
  Resolve each `recordDigest` against the execution's acknowledged evidence
  links. Verify the retained record, including its scope, execution and
  exact source descriptors under [AWC-R59](../audits/worker-completion.md).
  The entry's `sourceDigest` selects a material from that record. A proposal,
  source-only link or final report grants no check membership.
- Each digest must select exactly one revision in its stated parent.
  Read the retained bytes with the original type, size and digest checks.
  Both paths accept only a JSON object with `schema` equal to
  `contractor.research.reading.v1`, the same `treeDigest`, forecast `id`
  and integer `observed` of 0 or 1. The producer owns source interpretation,
  prior forecasts, grouping and the basis for declaring a constraint.
  The digest binds identity and does not attest timing or truth.

Only a Project receipt selected for a predeclared constraint produces a
`facts` row. A Project reading of a noisy check and an Audit reading of
that check both contribute to `evidence`. Reject Audit readings for hard
constraints. Apply SOP-R31 validation, collapse equal answers by question
across both paths and reject disagreements. Emit answered rows in frozen
forecast order with both arrays present, even when empty. An unanswered
question contributes no vote. Failure to resolve a selected input is a
permanent `invalid_request` without partial publication. Reconcile replay,
cancellation and storage errors under [FAIL-SOP-1](../platform/failure-model.md).
Original retention is unchanged. Apply [LIM-SOP-7](../platform/limits.md)
before processing. These tables convey no verdict or new read grant.

## Translating hypotheses before measuring outcomes

**SOP-R33.** The example Workflow `research-forecast@1` requires a separately supplied
catalog. It is not shipped. It freezes one small Audit
tree, runs the interpreter in [ART-R150](../artifacts/artifact-store.md) and
computes its forecasts. Both Server operations use SOP-R14 without arguments.
Use strict JSON under SOP-R31 and [LIM-SOP-8](../platform/limits.md). No
operation accepts observations or publishes a verdict.

`registry-snapshot@1` checks the same Project input authority as SOP-R32.
Its `selection` requires schema `contractor.research.registry-selection.v1`,
`auditId`, exact positive `auditRevision` and `fields` mapping 1–8 SOP-R29
identifiers to nonblank descriptions up to 256 UTF-8 bytes each. Check
current Audit ownership, Project, revision and absence of a deletion request
before and after the bounded read. Reject an empty or truncated page, pending
fixed entries, several roots, cycles, excessive depth or missing exact parents.
An updated parent cannot replace an earlier parent revision. Stale input
requires a new selection. Never continue with a different snapshot.

The output schema `contractor.research.registry.v1` retains `auditId`,
`auditRevision`, `fields` and a complete `hypotheses` array in ordinal order.
Each row has a short `key` (H1, H2 and so on), immutable `id`, `revision`,
`statement`, `scope` and optional `parent` resolved to the corresponding key
using both ID and revision. Only the registry is bound to the Worker. Neither
the test menu nor evidence, earlier verdicts or the grounds field are inputs
to translation. Authored text can still contain clues. An author must exclude
held-out answers from this text.

**SOP-R34.** The Stage signature selects exactly one form of `evaluate-rules@1`.
With a required `vocabulary` slot, use SOP-R35. Reject an optional slot at
configuration time. Missing or invalid vocabulary content fails the typed
Stage without falling through to binary evaluation. With no vocabulary
binding, the result stays private to the Run. Both forms evaluate declared
comparisons over frozen inputs. The Workflow chooses the form and supplies
the rules. Only the producer interprets material to create those rules.

The binary form consumes the exact registry, rules under
ART-R150 and an immutable menu. Revalidate the registry shape, graph, version
keys and rule grammar. Require the registry digest and one decision per key
in order. These are ordinary documents. Only SOP-R33 reads the registry and
establishes provenance. A standalone call does not authenticate an upload.

The menu uses schema `contractor.research.menu.v1`, `level`, `width`,
`targetPpm`, `constraints` and `sources` as in SOP-R31. Replace each forecast
with an `id` and `values` containing exactly one signed 32-bit integer per
declared field. Zero is a value. Require 1–24 total questions. Evaluate each
concrete version in registry order with integer comparisons, projecting
true to 1 and false to 0. Keep all nodes and their links. Only concrete
versions get a column. Preserve identical columns for SOP-R31 grouping.
An open parent cannot suppress a concrete descendant.

For at least one concrete column the output is a valid SOP-R31 tree. Each
node ID prefixes a shared suffix with its short key and an underscore.
The suffix is the first 32 lowercase hex digits of SHA-256 over the concatenated
ASCII `sha256:` digests of the exact registry, rules and menu, in that order.
This keeps menus with the same predictions distinguishable. Use the complete
digest of the exact tree for SOP-R32 readings.

If all versions remain open, return schema `contractor.research.open.v1`
with `registryDigest`, `rulesDigest` and `menuDigest`. The open result is
successful but ineligible for ranking. Inspect the rule reasons before
revising the statements or vocabulary. A malformed rule, wrong digest,
invalid menu or overflow fails with `invalid_request` and no partial result.
Use SOP-R14 publication and recovery. No new retention owner is introduced.

## Common research table

**SOP-R35.** `evaluate-rules@1` and `compare-predictions@1` are independent
argument-free operations under SOP-R14. Apply strict JSON as in SOP-R31 and
[LIM-SOP-9](../platform/limits.md). Invalid inputs, stale pins or overflow
fail with `invalid_request` before publication. Use the same claim, replay,
transient error, cancellation and retention rules as SOP-R32.

The bundled `research-cycle@2` AuditProfile binds a JSON `vocabulary`
and `material` (text/plain or application/json) to two `research-branch@1`
Runs. The profile selects `policy.hypothesis_tree: single_seed` under
[HG-R20](../audits/hypotheses.md) so each author must link every proposal
to the pinned seed, directly or through local parents. The author can
correct a missing parent before the tool saves any output. One explores recurring explanations,
the other looks for alternatives or exceptions. The material supplies the
subject. Each assignment requests at most one family and two refinements.
The Audit cap is seven hypotheses including the root. This is a producer,
with no automatic dispatch of a prediction or observation Run.

The caller supplies the same vocabulary and an exact Audit selection to
a separate `research-predict@3` Workflow. The Project owns
this handoff. Version 3 marks only `tree` as a Project material under
[PRJ-R52](../artifacts/projects.md).
The Server does not attest that two independently supplied vocabularies
match across Runs. The Workflow first takes a SOP-R33 snapshot. `fields` describes
the inputs in natural language. The interpreter gets this snapshot and a
`vocabulary` under [ART-R151](../artifacts/artifact-store.md). The vocabulary
has schema `contractor.research.vocabulary.v1`, a nonblank `goal` of at most
1024 UTF-8 bytes, `types` declaring exactly the fields as `string`, `boolean`
or `integer` and `outcomes` mapping 2–16 SOP-R29 identifiers to distinct
scalars. A scalar is a nonblank string of up to 160 Unicode characters, a
boolean or a signed 32-bit JSON integer. Compare by type and value without
coercion. In particular `false`, `0` and `"0"` differ.

The prediction operation rechecks the registry, vocabulary and ART-R151
rules, exact digests and complete ordered keys. Its separate `menu` has
schema `contractor.research.questions.v1` and 1–24 ordered `checks`. Each
check has a unique `id`, a nonblank `question` up to 512 UTF-8 bytes, an
origin `group`, `channel` of `fact` or `evidence`, `outcomes` listing at least
two distinct vocabulary names and `values` supplying every field at its
declared type exactly once. IDs and groups follow SOP-R29. There is no
measurement in these inputs. Compute all applicable cases. A false scope
yields `outside`. An open version, no matching case or differing matched
outcomes yields `unknown`. Matching cases that agree yield that one scalar.
Reject a forecast outside the declared alternatives.

Publish `contractor.research.table.v1` in the `tree` slot. Include `goal`,
the exact `registryDigest`, `vocabularyDigest`, `rulesDigest` and `menuDigest`,
`versions` and `checks`. Versions retain `key`, `id`, `revision` and optional
`parent` from the snapshot. Checks retain `id`, `question`, `group` and
`channel`, resolve `outcomes` to the actual scalars and replace `values` with
`predictions` keyed by every version. A cell contains exactly one of `value`
(a declared scalar), `unknown` or `outside` (each a nonblank reason up to
160 characters). An omitted cell is invalid. The table keeps open versions.
The digest binds the exact table. It cannot certify timing or authorship.

**SOP-R36.** Compare a frozen SOP-R35 table without reading producer rules
or interpreting the domain. Require exactly one of two binding sets. Both reuse the same claim,
publication receipt and retention lifecycle. For `tree` and `selection`,
the operation uses the Project path described below.

For required `state` alone, use the exact SOP-R37 state up to 64 KiB
under LIM-SOP-10. No Project selection, source fetch, registry lookup or
recommendation. Validate the entire pool and reject even identical
duplicate observed IDs here. Emit `contractor.research.evidence-table.v1`
in `comparison` up to 32 KiB. Pin `state` by exact ref and digest. List
`versions` as exact candidate keys in input order. For each check in order
emit one row with `id`, declared `originGroup`, Boolean `measured`, and
`cells` in version order. Preserve `outside` and `unknown` predictions
independently of measurement availability. For concrete predictions use
`unmeasured` or the typed SOP-R42 `match` or `conflict`. Include the
last recorded reading result descriptor as `readingRef` when present,
otherwise null. This reference is reported provenance from state history,
never authority or proof of independence. No history text is exposed.
An empty pool yields empty versions and rows. The model-visible join
is specified by [ART-R152](../artifacts/artifact-store.md#ART-R152).

The bundled `research-compare@3` Workflow
invokes this operation once. Version 3 marks `comparison` as a Project
material under [PRJ-R52](../artifacts/projects.md).
Revalidate the table including all digests, up to 16
versions with unique SOP-R29 keys and unique resource IDs, positive exact
revisions, all parents present, depth up to six and no cycles. The comparison
also accepts flat pools and forests from other producers. A table grants
no access to the named versions. Retain the single-root requirement at
the SOP-R33 registry boundary.

Use the same Project selection, owner and exact-source resolution as SOP-R32
with `treeDigest` over the table bytes. A selected measurement has schema
`contractor.research.answer.v1`, `treeDigest`, check `id` and `observed`
from its scalar domain. A `fact` check requires a Project receipt. Either
path can supply an `evidence` check. Collapse equal repeated answers for an
ID across both paths. Conflicts or a failed selection reject the whole turn.
Each turn recomputes from this complete selection. Never accumulate scores
from earlier comparisons.

Only a concrete contradiction on a fact excludes a version. Put versions
without any concrete consequence in `open`. Group other survivors by equal
concrete forecasts on the full menu with all nonvalues treated as missing.
Keep all member keys. One origin contributes at most one support, conflict
or mixed count to a class. A mixed origin has both matches and mismatches.
Order classes by fewer conflicts, then more supporting groups, fewer mixed
groups and original order. Parentage never conveys votes.

For each unanswered check count unordered class pairs with unequal concrete
answers. Skip checks with no surviving concrete forecast. Maximize this
count, then prefer an unused group, then the earliest applicable class
and finally menu order. Emit `contractor.research.comparison.v1` with
`treeDigest`, `observations` (unique count), `classes` (each with `members`,
`supportGroups`, `conflictGroups` and `mixedGroups`), `open`, `excluded`,
`pairs`, `kind` and `reason`. Include `choice` only for a selected check.

| Kind | Reason | Condition |
|---|---|---|
| `discriminate` | `distinct_predictions` | Positive split count |
| `verify` | `testable_prediction` | Concrete forecast remains to check without a split |
| `clarify` | `no_testable_version` or `unresolved_versions` | Open leaves remain without an eligible check, respectively without or with surviving classes |
| `expand` | `contradicted` | All testable versions excluded and no open leaf |
| `stop` | `no_further_check` | No further check or open leaf |

An open parent remains visible but cannot by itself force another round.
These are check recommendations. No dispatch, calibrated confidence,
automatic acceptance or background registry update follows. A caller
must acquire an observation separately and pin a new selection.

**SOP-R37.** `select-action@1` selects one permitted action without acquiring
observations or invoking a model. Apply SOP-R14 and
[LIM-SOP-10](../platform/limits.md). Read only required exact `state` and
`source` artifacts. Validate both descriptors, the JSON media type and the
source digest. The producer owns the normalized projection of source bytes.
Use the persisted Stage balance, declared action table and literal policy.
An expired claim, missing input, changed binding, unknown action or invalid
projection prevents publication. Replaying a committed selection verifies
its exact revision under the original snapshot.

The closed JSON object `contractor.research.state.v1` has `schema`, `goal`,
`sourceDigest`, `turn`, `candidates`, `observations`, `history` and ordered
`menu`. Reject nulls, duplicate fields and undeclared members. IDs follow
SOP-R29. A versioned key is an ID and a canonical positive exact integer
separated by `@`. The four lists are required even when empty.

- A nonempty pool requires `table` containing the frozen SOP-R35 JSON object
  with the same goal. For the empty pool omit the table and require empty
  observations. Candidates follow table order with `key` equal to the short
  key plus `@` and the exact revision. Retain `rule`, `assumptions`, `scope`,
  `producer` ID and boolean `reserve`. The table owns identity and parentage.
- Each observation is a SOP-R36 answer bound to the exact embedded table
  bytes. Collapse agreeing repeats and reject conflicts. Classify on the whole
  table using SOP-R36, including origin groups and typed scalar equality.
  A unique best active class supplies a testable forecast. Open versions
  remain eligible for refinement. The producer owns this normalized input.
  It cannot confer Project receipt authority or prove observation timing.
- A menu row contains only an `action` alias and versioned `target`. Each pair
  occurs once. Verification addresses a frozen check as `id@1` in this table.
  Derive all predictions from that row, keyed by version in the decision.
  Distinct concrete outcomes separate a pair. Unknowns, outside-scope cells
  and duplicate columns give no additional weight.
- History has exactly `turn` rows with distinct `decisionDigest`, `attemptDigest`
  and boolean `productive`. Exclude an unproductive attempt until the source
  digest, kind, target, visible versions, substantive forecasts or evidence
  change. Ignore order, aliases, prices, turn, explanation wording and artifact
  identity for this exclusion. The exact decision still binds the original bytes.

Choose mode requires the closed [WFL-R106](../configuration/workflows.md)
call and a Run token balance. Search permits `explore`, `expand` for a viable
reserve and `refine` for an active version. Verification needs a testable
active forecast. `observe`, `discriminate` and `falsify` require a fresh
target. `discriminate` requires a split and `falsify` a testable unique leader.
`reread` uses a known observation version. It may recheck an exclusion
with a concrete forecast even when no active alternative remains. Adaptive
selection gives this the same priority as reopening a reserve in an empty pool. Check the summed grants against
available capacity, preserving the verification reserve for search. Only
the ordinary Stage admission may reserve or spend tokens.

All arguments are literal strings. `mode` defaults to `choose`. The only other
mode, `finish`, requires no call or dispatch gate. It abstains unless SOP-R43 applies. Require one
`strategy`. Additional numbers are canonical unsigned decimal strings.

- `round-robin@1` begins at turn modulo menu length, wraps and skips exclusions.
- `explore-verify@1` prefers search before `cutoff` (0–16, default 2), then
  verification. Allow the other phase if the preferred phase is unavailable.
- `greedy@1` prefers the leader as target or with a concrete forecast.
- `epsilon-greedy@1` requires `seed` (0–2147483647) and `epsilonPpm`
  (0–1000000). Hash the encoded policy, turn, state digest and menu digest
  as a JSON array with SHA-256, omitting the independent SOP-R43 fields from the policy for this draw. Use the first two big-endian 64-bit words
  modulo one million and the eligible count for the exploration test and
  index in greedy order. Otherwise use greedy.
- `adaptive@1` restores a viable reserve before reopening an empty pool.
  Otherwise prefer a split, a counterexample to the leader, a testable
  leader forecast, a reserve, then a search alternative. A tied pool with
  only nonseparating checks stops. Break equal priorities by declared order.

Publish `contractor.research.next.v1` with `schema`, `turn`, exact `state` and
`source` descriptors, `menuDigest` over ordered rows and pinned actions,
`policy`, `balance`, `kind`, `reason`, `phase`, `requestedTokens` and `ranking`.
Each ranked pair records priority, token cost and reason including exclusions.
`execute` adds the dispatch alias `action`, its pinned `actionKind`, `target`,
`attemptDigest` and the selected verification forecasts when applicable.
The alias identifies the chosen Workflow and binds its result. Only the kind
determines which typed action the Worker may perform. By default `stop` has `outcome` and `phase` equal to `abstain`
and no action. Distinguish `finish`, `turn_limit`, `empty_pool`, `exhausted`,
`insufficient_evidence` and `budget`. No stop implies a proven hypothesis.

## Private JSON from a Run parameter

**SOP-R38.** A Workflow can materialize one required Run parameter as a JSON
artifact through the model-free entry Stage `handoff` with operation
`parameter-to-artifact@1`. Its only argument is `collected`, bound directly to the
required string parameter chosen by the author. The collection driver binds
the parameter named `collected`. The operation takes no input artifacts,
emits only the required `application/json` result `collected` at
`handoff/collected`, and advances to the consumer on success. It has no
Workflow output or result or action gate. Project publication through a
binding alias or an exact copy is invalid.

Check the byte limit in [LIM-SOP-10](../platform/limits.md) before parsing.
Accept a single valid UTF-8 JSON object or array without duplicate keys or
invalid Unicode escapes. Reject all other payloads permanently. Store the
exact string bytes, including whitespace, escapes and number spelling.
Reconcile an interrupted write under SOP-R14. Validate the pinned argument
and destination again before committing. The consumer validates its own
schema and smaller limits, including SOP-R29 for selection. Only the prelude
receives the raw parameter in its StageContext. Later Stages pin ordinary
Run artifacts under [SCH-R15](scheduler.md) and may not bind that parameter.

The collection driver assembles producer outputs in the declared order and
keeps one exact collection in its assignment journal, including when there
is no consumer. For a consumer it reuses the Run creation key and checks the
returned exact handoff revision against the journal bytes. An ambiguous
creation cannot authorize another Run. For seeded decisions the original
source is still an independent, pinned Project input. The consumer owns the
handoff until Run deletion. No Project upload, new receipt or cross-Run
hold is required.

The original upload path exposed intermediate state even when all Workflow
outputs were private. The bounded parameter uses the existing Run request
and remains visible as ordinary Run data under [RUN-R15](runs.md). It
costs one model-free Stage and a persisted parameter in addition to the
Run artifact. Revisit this choice if collections exceed the limit or
require confidentiality beyond ordinary Run access.

## Checking selected files and structured documents

**SOP-R39.** `manifest-check@1` accepts one literal argument `mode`, either
`exact` or `subset`. Bind `manifest` and at least one other named file.
Each file binding is mandatory. In `subset` the manifest binding may be
optional. Return a private `report` with `compared` and the status from
SOP-R18. On a subset match, include `manifestRunId` for provenance. The
analysis Workflows declare their ZIP and Markdown inputs and map the report
to their provenance output. Neither mode resolves references from the file.

In `exact` require one ordinary
`application/json` manifest and one or more other named bindings, all
mandatory. Read only the pinned manifest payload and use exact metadata for
the files. Require a strict `contractor.artifact-manifest.v1` object, valid
Run ID and exact descriptors with explicit media type, byte count and digest.
Require identical sets of slot names and matching media type, size and digest
for each. Never dereference supplied IDs or revisions. The manifest may
describe a different Run. Matching content grants no rights and says nothing
about authorship. The exact mode requires a manifest and disallows extra
entries. The subset mode in SOP-R18 accepts additional validated entries.

In exact mode return `status: matched`, the selected `manifest` descriptor and the current
descriptors keyed by slot in `compared`. The checked archive Workflow selects
the independent manifest and packages the same pinned source and document.
The archive contains its own manifest. Keep the check report private under
[WFL-R69](../configuration/workflows.md).

**SOP-R40.** For `document-validate@1` read exactly one UTF-8 document with
media type `application/json` or `application/yaml`. Reject trailing documents,
duplicate decoded keys, invalid Unicode and anything outside
[LIM-SOP-11](../platform/limits.md). For JSON use strict syntax without
rounding or interpreting numbers. For YAML require scalar string keys,
JSON-compatible scalar values under the common YAML scalar rules, and ordinary
mappings and sequences. Reject merge keys, explicit tags, anchors, aliases and
complex keys. Never expand aliases, load external data or infer a schema.

Return `status: valid` and the exact `document` descriptor. Keep the report
Run-local. Checked merge and rebase Workflows validate the clean intermediate
before generating the review patch. Only after both stages succeed may an
exact copy of that same binding supply the document output under
[WFL-R70](../configuration/workflows.md). Keep conflict handling and the
separate adoption check unchanged. General text merges remain available.

Both checks use SOP-R14 and LIM-SOP-11. Invalid selection, syntax, mismatch
or overflow fails permanently with `invalid_request` and a fixed diagnostic
identifying the check without file content or parser messages. No positive
report or downstream release follows failure. Earlier Stage bindings retain
ordinary Run ownership. Use the existing claim and exact publication checks
on cancellation, timeout and replay. No new Project mutation or retention
owner is introduced.

## Merging JSON fields

**SOP-R41.** For `json-merge@1` require three exact `application/json`
objects. The caller selects the common ancestor `base`, current `left`
and proposed `right`. Apply the JSON syntax of SOP-R40 to **all** inputs
before comparing them, including unchanged versions. Use
[LIM-SOP-12](../platform/limits.md). Apply the same limits to the result.

Compare decoded keys and strings exactly. Object member order and whitespace
do not affect equality. Compare numbers by their original tokens, so `1`
and `1.0` differ and large integers retain their precision. Compare arrays
as indivisible ordered values. A missing key differs from a key holding
`null`. For each key present as an object in all three versions, recurse.
For every other key, accept identical changes once. When only one side differs
from the base, use that side, including deletion. Otherwise fail with permanent
`conflict`. In particular, different additions to the same absent key,
deletion against an edit, or incompatible edits to one array cannot be
resolved by inferring another base or pairing array elements.

Keep the exact bytes of `left` when the merged value equals it. Otherwise
encode a compact UTF-8 object with keys sorted by UTF-8 bytes at each level,
Go JSON string escaping, original number tokens and one final LF. Whitespace
and key order may change in a modified document. No schema or external
reference resolution takes place.

Use SOP-R14 for ownership, publication and replay. Invalid media, malformed
input and overflow fail with permanent `invalid_request`. Incompatible
changes and destination collisions fail with permanent `conflict`. Return
no partial document or excerpts. The operation has no conflict report or
special transition. Use the ordinary failure path.

The separate `document-merge-json@1` Workflow compares the result to the same
`left` via `artifact-text-diff@1`. After a successful patch, `artifact-copy@1`
releases that same binding as `merged_document`. The two declared materials
are the document and `merge_patch`. No stage replaces the selected Project
head. An explicit adoption uses SOP-R28 with `left` as its source input.

## Updating one research turn

**SOP-R42.** `apply-action-result@1` is an argument-free Server transformation
under SOP-R14 and [LIM-SOP-10](../platform/limits.md). It spends no model
tokens, including at a zero or uncertain balance. Publish one successor or
return an invalid input failure without partial output. Use the existing
Stage claim and exact publication receipt. The updated state and its
exact copies remain private to the Run. Cancellation or lost ownership
blocks writes. Repeated publication must recover the same revision and
content. Ordinary Run and Project retention applies throughout.

The two allowed sets of required JSON inputs share the SOP-R37 state,
source and Run budget. The producer owns source interpretation. No domain
field, hidden answer or confidence score is supplied to the operation.

- Initialize at turn zero with an empty observation list and no previous
  `seed`. Read `tree`, `selection` and the immediate successful SOP-R36
  `comparison` over the same revisions. Require the exact embedded table,
  verify the authorized selection through SOP-R32, recompute the comparison
  and require byte equality. Preserve all three exact descriptors in `seed`.
  Collapse repeated answers by check ID in table order. Do not increment the
  turn or accept a receipt ID from a Worker.
- Advance one turn with `decision` and `result`. Follow the committed next
  edges in the same Run through the join and at most eight callee Stages
  to the selecting SOP-R37 Stage. Use the original incoming edge for a retried
  destination. Require the successful action output, exact join input and
  output, exact selector state, source and decision revisions, the executed
  alias and its summed grants. A paid Stage must have been admitted once.
  Replay the pinned policy and prior balance and require the exact execute
  decision including its forecasts. Record the update Stage balance under
  [RUN-R116](runs.md) even after overrun. Never invent spend, start a
  second call or interpret failed delivery as an observation.

The closed action result has `schema` equal to `contractor.research.result.v1`,
the selected zero-based `turn`, `action` and `target`, `reason` of 1–160
nonblank characters and one `kind`. Only the following payloads are valid.

- `inconclusive` carries no payload. An empty proposal also records the
  attempt with `productive` false. Suppress the same ineffective choice
  under SOP-R37 until substantive inputs change.
- `reading` requires a verification action and one typed `observed` outcome.
  Use the selected row for identity, applicability, origin and reliability.
  Only `reread` may replace a known answer. An unchanged value gives no new
  vote. A correction increments the reading revision and replaces just that
  contribution. Record each frozen forecast's match, conflict, unknown or
  outside status separately. Apply SOP-R36 over the entire current selection.
  A soft conflict affects ranking only. Only a pinned applicable fact may
  exclude a version. Corrected answers may restore previously excluded rules.
- `activate` has no payload and reopens the exact eligible `expand` reserve.
- `candidates` for `explore` or `refine` may add arrays `candidates` and
  `checks`. Each addition requires a unique local SOP-R29 `key`, `rule`,
  `assumptions`, `scope`, `reserve` and `predictions` for every existing
  check. Optional `parent` and `replaces` identify earlier versioned keys.
  Refinement must name the selected version in either link. Replacement
  requires the live target and same scope. Retain the local name, introducing
  turn, producing slot and original result. Assign a unique column with
  revision one or the replaced revision plus one. Neither link transfers a
  vote. Mark forecasts for previously observed rows unknown in the successor.
  Preserve the old leader as `incumbent` pending a fresh separation or a
  reliable contradiction. Recompute `supersededBy` only for reliable
  distinguishing constraints favoring an unrejected replacement. A
  correction can undo supersession.

New checks use SOP-R35 with `evidence` reliability, existing versioned keys
and new local names. Only declared action aliases can be offered for new
rows and versions. Empty pools need a first table with predictions. Keep
typed forecasts for every column, including reserves. Derive updated
registry, rule and menu digests from the new versions, formulations and
rows. Use the initial source digest for a new vocabulary. Rebind active
answers to the new encoded table and preserve previous bytes via exact
links. Compare complete equal concrete vectors only within equal scopes.
Recompute after every change. An unknown, outside cell or empty vector
cannot merge alternatives. Splitting a class creates no observation.

Each turn appends one SOP-R37 history entry. Its `trace` binds the previous
state, decision revision and result, selection and final callee execution
IDs, action, target, result kind, reason, authoritative balance and optional
reading revision and assessments. Trace and seed links are provenance only.
They never authorize further reads. Reject excess versions, rows, menu
pairs, turns or bytes without eviction. On stop preserve the exact decision.
For a terminal Server decision, run SOP-R37 finish on the final updated
state at exhaustion. Both Server paths abstain by default. SOP-R43
defines the optional exception. A Workflow without SOP-R43 may instead
bind the entering or last updated state under
[WFL-R103](../configuration/workflows.md#WFL-R103) to a terminal model
review on both exits. The separate [ART-R153](../artifacts/artifact-store.md#ART-R153)
assessment consumes its own grant and leaves the selection unchanged.

### Scoped evidence decisions

**SOP-R43.** The Workflow author may enable one evidence rule for the entire
[SOP-R37](server-operations.md) cycle. Pin three literal strings on every
selection including `finish`. Omit all three to preserve the original policy,
decision shape and abstention. Reject partial pins and any other values.

- `evidence` is `coverage@1`. Its `calibration` is
  `sha256:1618ed54f1a170bee19c5f0224b7ed36f3abd3a6fee9ebff502592d87c34d730`,
  identifying the frozen reliable coverage calibration panel.
- `origins` is eight comma-separated `check=group` pairs of SOP-R29 IDs
  without spaces. Each check occurs once. Use eight singleton groups or
  four groups of two. This pins the author's explicit assertion that these
  fact checks are reliable under their tested conditions and different
  groups have independent origins. Raw labels supply no such guarantee.
  Reject any other fact, reassignment or use of a pinned ID for soft evidence.
  Record uncertain material as separate `evidence` checks.

Apply [WFL-R107](../configuration/workflows.md) and
[LIM-SOP-10](../platform/limits.md). Start with an unmeasured input state.
Reject an imported history, incumbent, seed or answer. On every subsequent
assessment require the immediate successful SOP-R42 execution, its accepted
state revision, selection path and same pinned source. A required read
failure, false origin, malformed trace or stale revision fails the operation
under [FAIL-SOP-1](../platform/failure-model.md). Existing claim checks,
publication receipts, cost accounting and artifact retention apply unchanged.

Evaluate under the pinned balance before any dispatch and on the last
updated state, including at zero available tokens. Emit `evidence` with a
`verdict`, ordered `checks` and `limitations`. Its verdict is independent of
the exit reason, action strategy, ordering and grants.

- Empty pool or no consistent version gives `no_fit`. Require four active
  versions of one scope, the eight pinned facts, two or three outcomes per
  fact and concrete predictions on all of them. A projection outside these
  bounds gives `outside_calibration`. Do not silently drop a rival.
- Count only forecasts made before the first answer to that question.
  A later version cannot earn credit through a reread (`not_prospective`).
  Corrections replace a reading and retain the prior result in history.
  Every current fact must match the candidate. Multiple consistent
  versions give `tie`. One consistent version with a missing fact or fewer
  than two distinct groups contradicting any one rival gives
  `insufficient_evidence`. Optional evidence cannot fill a gap or erase
  a contrary fact.
- Only a fully supported version gives `supported` and includes `candidate`
  with the exact key, rule, scope, assumptions and provenance. Stop before
  dispatch with `outcome: accept`, `phase: assessment`, zero requested
  tokens and reason `evidence` or `finish` respectively. Otherwise continue
  under SOP-R37 or abstain. A nonempty menu without a useful selection
  can stop for `no_discriminator` independently of the verdict.

Each check records ID, channel, group and status. An observed check cites the
one-based history turn, reading revision and result digest in the exact state.
Together these identify the question, frozen predictions, outcome, decision,
result and charge. Report `open` and `observed` in the absence of a single
comparable leader. For a unique leader distinguish `match`, `conflict`,
`open`, `unknown`, `outside` and `not_prospective`. Retain contrary soft
observations and unresolved conditions even on acceptance. The limitations
`tested_conditions_only`, `declared_origins` and `untested_exceptions_open`
always apply. A scoped decision makes no claim about omitted rules, wider
conditions, the reliability of the producer or universal refutation. It
creates no Audit conclusion or admission under
[ACT-R4](../audits/common-contract.md).

## Composing Markdown from a selection

**SOP-R44.** `document-compose@3` takes no arguments. Use named Markdown
sections in slot order under SOP-R18 or a single material set. The slot
`materials` is reserved for set mode. Reject mixed inputs and sets bound
under any other slot. Set mode requires one mandatory `materials` binding to
a declared Workflow material set in `inputs`. Revalidate the whole selection,
including excluded members, through the same original-source and local-fork
checks as SOP-R19. The descriptor grants no read authority. Keep only the
members whose exact media type is `text/markdown`. Ignore file extensions.
Deduplicate complete original descriptors under ART-R143. Order them by
namespace, name and revision in ascending byte order with the canonical
descriptor as the final tie breaker.

Check the aggregate selected byte count before fetching any member body.
Read only the verified exact copies in this Run. Compose as in SOP-R18,
naming the sections `part-01` through `part-32` in order and citing the
original namespace, name, revision and digest for each section. Apply
[LIM-SOP-13](../platform/limits.md). No matches, non-UTF-8 or NUL in a
selected section and oversized input or result fail permanently with
`invalid_request` and no document. Publication and replay follow SOP-R14.

The selection remains private. Only the composed Markdown can be a Project
material. The consuming operation reads the already prepared forks directly.
A separate intermediate set would need a new trusted input boundary.
Revisit that choice only if another consumer needs the filtered set itself.
Both modes use the same size checks and output format.

**SOP-R46.** `select-question@1` accepts one exact JSON `menu` up to 32 KiB,
no operation arguments and no source text. It produces one JSON `decision`
up to 32 KiB under the publication and replay rules of SOP-R14. The input
has kind `menu`, an exact Artifact reference `state`, zero to three distinct
`hypotheses` and two or three distinct questions. Each has a `question` text
and a `groups` array. Each group has a distinct `expected` observation and
nonempty `members` containing one-based hypothesis positions. Positions
may occur at most once per question. All texts are nonblank, at most
1,024 characters, with distinctness evaluated after trimming whitespace.
Absent positions have unknown forecasts. With an empty pool all groups
must be empty. Reject any malformed menu, including an invalid unselected
entry, with `invalid_request` and no publication.

Rank by decreasing number of unordered pairs in different known groups,
then decreasing number of known positions, then increasing question text
in UTF-8 byte order. The result has kind `ask`, unchanged `state` and
`question`, and `predictions` of known `hypothesis` and `expected` texts
in pool order. The reference does not authorize reading the state. The
consumer checks that it matches the carried state before observation.
The same projection applies to the model's one-based choice. Grouping
is supplied by the generator. Neither selector establishes truth or
publishes a Project claim.

For an isolated `passthrough@1` Worker offering both `propose_questions` and
`request_review` from `text-artifacts@1` or `inquiry-design@1`, validate the
handoff at Workflow resolution. The latter requires both alternatives and
the single required output slot `decision` from [ART-R160](../artifacts/artifact-store.md). Its own `decision` must gate on `kind` equal to `stop`. The stop
edge must bypass both question selectors. The continuation must bind that
result as the required `menu` of either `select-question@1` or an isolated
`choose_question` Worker with the same required `state` binding.

Before dispatch and on recovery validate the exact candidate against the
producer's pinned `state`. Accept only the complete menu above or a closed
object with `kind` equal to `stop`, that same `state` and a nonblank `reason`
of at most 1,024 characters. Both variants fit the 32 KiB limit. A malformed
candidate or mismatched state fails the result contract before either reader
runs. Use the accepted menu revision and, for the Worker, the producer's state
revision even if a newer revision exists. Direct Artifact inputs to
`select-question@1` still undergo the full menu validation at the operation.
