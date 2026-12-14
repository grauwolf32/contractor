# Collect isolated research outputs

`assignment.py` drives a finite assignment through the ordinary public API.
It does not create Projects, publish configuration, change admission or select
models. The caller supplies an ordinary Project and an exact JSON source.
Credentials are read from `CONTRACTOR_TOKEN`, never written to the journal.

Two purposes share the same submission, collection and recovery path:

- `generation` concatenates complete JSON arrays in declared producer order.
  Local order, duplicate entries and local IDs survive. The JSON array places
  each element on its own line for bounded filesystem reads. Empty lists are valid.
  This path never calls the selector. A missing branch is a delivery failure.
- `selection` accepts two candidate positions, supplied by one producer or two.
  Rules and forecasts are collected against a frozen menu. An exact repeated
  rule produces `insufficient_candidates`; different rules with equal forecasts
  still enter the selector and can produce `no_discriminator`.

The caller freezes `research.assignment.v1` before dispatch. The strict plan
contains `id`, `projectId`, `source` (`ref` with namespace/name/revision and
SHA-256 `digest` without a prefix), `purpose`, `mode` (`serial` or `concurrent`),
Unix `deadline`, `pollLimit` (1–3600), `requestAttempts` (1–3), `tokenBudget`,
`measurementReserve`, ordered `producers`, `observations`, `checks`, and `selector`.
Each producer declares `position`, `workflow`, `contractDigest`, `role`,
`tokenAllowance`, `output`, and ordered `candidates`. Generation uses empty
candidate/menu/history arrays, zero measurement reserve and a null selector.
Selection uses two total candidate positions and a positive measurement reserve.
The selector declares `workflow`, `contractDigest` and `output`.

A Workflow contract digest is SHA-256 of `experiment.canonical()` applied to
`GET /v1/workflows/{name}/versions/{version}`. Preflight requires one isolated
passthrough producer Stage with one Worker and terminal failure transitions.
It resolves the configured ModelPolicy and checks its pinned token cap against
the branch allowance. Both branch allowances and the measurement reserve must
fit the assignment cap. No budget or model overrides are sent in Run creation.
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
reconciliation. Closed assignments never consume late output. `unresolved`
Run IDs and any `pending` creation keys remain in the journal when communication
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
