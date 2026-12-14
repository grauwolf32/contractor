# Collect isolated research outputs

`assignment.py` drives a finite assignment through the ordinary public API.
It does not create Projects, publish configuration, change admission or select
models. The caller supplies an ordinary Project and an exact JSON source.
Credentials are read from `CONTRACTOR_TOKEN`, never written to the journal.

Three purposes share submission, collection and recovery.

- `generation` concatenates complete JSON arrays in declared producer order.
  Local order, duplicate entries, local IDs and exact JSON numbers survive.
  The collector validates each element and copies its UTF-8 bytes, removing
  literal line breaks outside strings to keep each element on its own line
  for bounded filesystem reads. Empty lists are valid.
  This path never calls the selector. A missing branch is a delivery failure.
- `selection` accepts two candidate positions, supplied by one producer or two.
  Rules and forecasts are collected against a frozen menu. An exact repeated
  rule produces `insufficient_candidates`; different rules with equal forecasts
  still enter the selector and can produce `no_discriminator`.

- `seed` takes two independently generated lists through a domain adapter into
  [research-next](../../docs/spec/execution/server-operations.md#SOP-R37).
  Each producer can use its own local names. Only the collected state and the
  original material enter the selector.

The caller freezes `research.assignment.v1` before dispatch. The strict plan
contains `id`, `projectId`, `source` (`ref` with namespace/name/revision and
SHA-256 `digest` without a prefix), `purpose`, `mode` (`serial` or `concurrent`),
Unix `deadline`, `pollLimit` (1–3600), `requestAttempts` (1–3), `tokenBudget`,
`measurementReserve`, ordered `producers`, `observations`, `checks`, `selector` and `reader`.
Each producer declares `position`, `workflow`, `contractDigest`, `role`,
`tokenAllowance`, `output`, and ordered `candidates`. Generation uses empty
candidate/menu/history arrays, zero measurement reserve and a null selector.
Selection uses two total candidate positions and a positive measurement reserve.
The selector declares `workflow`, `contractDigest` and `output`.

A Workflow contract digest is SHA-256 of `experiment.canonical()` applied to
`GET /v1/workflows/{name}/versions/{version}`. Preflight requires one isolated
passthrough producer Stage with one Worker and terminal failure transitions.
It resolves the configured ModelPolicy and checks its pinned token cap against
the branch allowance. Both branch allowances, the optional reader allowance and the measurement
reserve must fit the assignment cap. No budget or model overrides are sent in Run creation.
Each producer receives the same `source` and only its own `assignment`,
`snapshot`, `role` and `positions` string parameters. Serial mode never feeds
the earlier result to the next producer.

For selection a producer's declared JSON output is:

```json
{
  "schema": "research.forecast.v1",
  "assignment": "example",
  "snapshot": "<64 lowercase hex characters>",
  "candidates": [{
    "id": "local_rule",
    "rule": "Bonus starts at 100 inclusive",
    "predictions": [
      {"id": "amount_99", "value": 0},
      {"id": "amount_100", "value": 1},
      {"id": "amount_101", "value": 1}
    ]
  }]
}
```

All observation and check keys must occur once per candidate. Row order is
irrelevant; candidate positions and menu order are frozen. Every producer
payload is bounded at 32 KiB before download. The combined generation array
has a 64 KiB limit; the SOP-R29 proposal has a separate 32 KiB limit. Oversize
content fails, without truncation. Source-specific interpretation and rule
identity stay in this adapter. `collect.align` only aligns keyed values.

The output is published as the Project artifact `research/{id}_collected`.
Only its checked bytes and exact new input revision reach the selector Run;
foreign RunScope references never become consumer input authority. The
journal retains original Run/revision/digest provenance and list index ranges
or candidate positions. It records each native Stage attempt, execution
intervals, known tokens and retained LLM-cost coverage separately. Absence of
pricing stays unknown. The source fork is verified against the frozen digest
before accepting an output.

```sh
python3 -B tools/researchcycle/assignment.py frozen-plan.json ./assignment-log \
  --url http://127.0.0.1:8080
```

Use a new assignment ID and directory for a different plan. Rerunning the same
command uses the saved journal and the same creation keys. One local writer
holds a file lock. HTTP retries are bounded, keep the same request and cannot
create another branch. Existing output revisions contribute once. CAS upload
replays check exact content before continuing.

The assignment deadline includes queueing and execution. SIGINT closes the
assignment, cancels only recorded owned Runs and performs bounded termination
reconciliation. Closed assignments never consume late output. The journal
records the unfinished Run IDs in the same write that closes the assignment.
If interrupted during cleanup, the next invocation resumes only that cleanup
with the saved cancellation keys and remaining attempts. Once cleanup ends,
`unresolved` Run IDs and any `pending` creation keys remain in the journal when communication
cannot establish the outcome; operator reconciliation is required before
starting another assignment. In particular, closure never repeats an unknown
creation after the deadline, because that could create new work. This journal
is not an unattended service or a service-side receipt store.

## Deterministic production-path proof

[The fixture](../../tests/e2e/testdata/research-collection) and
[process test](../../tests/e2e/research_collection_process_test.go) use real
Server, Runtime, public Artifact APIs and disposable PostgreSQL. Scripted
Gateway callbacks read the actual frozen source. Synchronization events prove
both producers entered before either finished in the two-slot cases. Reverse
completion, serial dispatch, a single available slot and a single producer
returning both candidates produce the same selection. A separate list case
preserves both copies of H2. No live model or quality inference is involved.

```sh
python3 -B -m unittest discover -s tools/researchcycle -p 'test_*.py'
# CONTRACTOR_TEST_DATABASE_URL must point to disposable PostgreSQL.
go test -tags=e2e -count=1 -timeout=20m ./tests/e2e \
  -run '^TestResearchCollectionAcrossProductionProcesses$'
make test-e2e
```

Production model admission is unchanged. The two-slot test adjusts only its
own disposable Server; local Qwen campaigns still use their configured serial
admission. Concurrent submission alone does not establish overlapping work.


## Optional interpretation by another Worker

Set `reader` to `{workflow, contractDigest, tokenAllowance, output}` before
starting the assignment, or set it to `null` for ordinary collection/direct
selection. A reader and a selector are mutually exclusive. For a forecast
assignment the reader consumes the same validated SOP-R29 document; it does
not require a selector Run first. Independent lists retain all elements.
An empty combined list is published as `[]`, recorded as `empty_pool`, and
never dispatches the reader. A missing branch cannot be mistaken for empty.

The reader Workflow takes only one required `application/json` input named
`collected`, no string parameters, one isolated passthrough Worker and terminal
failure transitions. Its allowance is checked against the pinned ModelPolicy
along with the producers, before any Run is submitted. The
[example Workflow](../../tests/e2e/testdata/research-collection/reader-workflow.yaml)
uses the existing restricted files profile: one read-only file at
`materials/collected.json`, `read_file`, and `write_report` to a separate
`text/markdown` output. Instructions contain the purpose and path, without
producer responses or a hidden answer. File contents reach the model only
through actual `read_file` results. A reader must follow `nextCursor` when
present. The list serialization keeps entries on separate lines.

For an already available same-Run output, use its actual binding in
`context.artifacts.collected` instead of `inputs/collected`; the same
`workspace.files` declaration applies. This does not grant cross-Run access.

The final poll may collect an existing consumer. Starting a new reader or
selector requires at least one more poll. If none remains, the complete
collection is retained and the consumer phase fails without creating a Run.

The journal records `collectionState` separately from `consumerState`, exact
consumer Run input, report binding/digest/size and its own native metrics and
cost coverage. Reports stay in the ArtifactStore (up to the ordinary 1 MiB
`write_report` bound); the local journal retains their descriptors, not another
copy of their text. The common deadline includes reader queueing and execution.
A lost reader submission acknowledgement retries its original key and input,
without resubmitting producers. Definitive Run failure is not replaced with a
new Run. Cancellation closes only outstanding owned work, preserves the complete
collection and reconciles release. Reopening a closed journal does not dispatch.

[The reader process cases](../../tests/e2e/research_reader_process_test.go)
exercise both document shapes, four actual cursor pages, a changed threshold
with unchanged instructions, a newer Project revision after Run creation,
lost reader acknowledgement, replay and consumer cancellation. Together with
the direct-selector cases they verify the two optional paths independently.
They use scripted model replies and disposable PostgreSQL, not a live Eval.


## Seed a comparison from two lists

Use `purpose: seed`. Pin the Project revision and the digest of its exact
bytes. The Project supplies `goal`, `questions` and `observations`. Each
question declares an `id`, its `question` text, origin `group`, `channel`
(`fact` or `evidence`) and its own `outcomes`. Outcomes may be strings,
booleans or signed 32-bit integers. Values compare by type and value.
An observation names the question and its `observed` value. Keep hidden
test answers outside this document.

In the frozen plan put the IDs of unanswered questions in `checks` and
copy `observations` exactly. The question order in the material is checks
followed by observed questions. Give each producer an empty `candidates`
list, a position, a role and its own token allowance. The selector uses
zero tokens. Use `reader: null` and `measurementReserve: 0`.

In `selector` set `workflow`, `contractDigest`, `output` and an ordered
list of `actions`. Each alias must be pinned in this Workflow as
`discriminate`, `falsify` or `observe`. The adapter offers each alias
for each unanswered question in order, at most 64 pairs. This consumer
performs selection and copies the decision. It does not acquire an answer.
The examples [orders](../../tests/e2e/testdata/research-collection/seed.json)
and [library](../../tests/e2e/testdata/research-collection/library.json)
use the same adapter with different questions, response domains and Workflow
aliases. The [caller fixture](../../internal/config/testdata/workflow-call/research-next.yaml)
is configured in the process test with a discriminator for each example.

Each producer writes a JSON array. For each proposal supply the following
fields. Replace the illustrative digest with the input SHA-256 without a prefix.

```json
[{
  "id": "A", "parent": "", "rule": "At least 100",
  "snapshot": "<source digest>", "scope": "orders",
  "assumptions": "amounts include tax",
  "predictions": {
    "amount_99": {"value":0},
    "amount_100": {"value":1},
    "amount_101": {"unknown":"rate missing"},
    "amount_102": {"outside":"exempt order"}
  }
}]
```

An empty parent denotes a root. Other parents must be earlier IDs from the
same list. The first element of the first declared slot becomes `P1_1@1`.
The second producer starts with `P2_1@1`, regardless of completion order.
`versions` maps these keys to local IDs and one-based list indices. Join by
position to `lineage` in the assignment journal for the original Run, revision
and digest. Only source observations supply votes, under their declared channels. All derived claims remain
forecasts, including matching ones from both lists. A repeated display name
in another list has no effect on origin or weight.

The adapter requires all cells for up to 24 checks including known observations.
It allows 16 versions total and six parent edges per path. Each list must fit
32 KiB. The embedded SOP-R35 table must fit 32 KiB. Both the combined collection and encoded state must fit 64 KiB each.
A missing delivery, invalid binding, incomplete usage or overspend blocks the
consumer. Two valid empty lists produce `empty_pool`. The `usage` journal
records branch shares, known costs and unresolved slots separately. Verify reported token
usage before comparing assignments. The selector requires a settled zero
token balance, no calls and no missing reports. Currency coverage may be
unavailable even for a free decision. The route can
still overrun a share before reporting usage.

Run `python3 -B -m unittest discover -s tools/researchcycle -p 'test_seed_state.py'`
for the adapter. With disposable PostgreSQL run
`go test -count=1 -tags=e2e -timeout=20m ./tests/e2e -run '^TestCollectedResearchStateAcrossProductionProcesses$'`
for opposite completion orders and a lost consumer submission reply.
