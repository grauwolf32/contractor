# Two measured turns through a Workflow

The [test Workflow](../../tests/e2e/testdata/research-cycle/workflow.yaml)
is a test example with nine explicit Stages:

`produce → select1 → archive1 → measure1 → update1 → select2 → archive2 → measure2 → update2`

A Worker publishes the initial F01 predictions. Each `research-select@1`
Stage consumes an exact proposal and chooses a check without a model call.
The ordinary `artifact-archive@1` operation packages the proposal and decision
with their exact descriptors. Runtime prepares that archive at `handoff/`
and the pinned trusted measurement program at `driver/` before the meter starts.
The Worker invokes `python3 -B driver/measure.py` and publishes only the
`contractor.research.measurement.v1` result. The F01 adapter and editor live in
test data. `research-observe@1` on Server validates the exact proposal, decision
and integer measurement, appends the original vector and publishes the next
proposal. Neither the model nor an external Python lifecycle owner assembles
that evidence package. A stop is handled before measuring; the update operation
rejects a stop or an unoffered/mismatched ID. Ordinary Artifact receipts and Stage
claims own publication, replay and fencing.

This explicit two-turn example is not the common cycle contract. The general
Server-owned Workflow repeat is tracked by V564-112, with domain-neutral
iteration state and a configurable budget. Existing SOP-R29 size/count limits
remain independent of that iteration budget.

The [process test](../../tests/e2e/research_cycle_process_test.go) uses real
Server, Scheduler, Runtime, Podman and disposable PostgreSQL. Its scripted
Gateway only supplies the initial predictions and tool calls. The trusted editor
actually computes the text result. The ordinary case measures ALN as one line
break and then selects ETL. A control editor adds a line break for the first
operation; the second choice becomes ILL without changing the predictions.
Native attempt metrics count all producer and meter calls. Both selector Stages
have no allocation or model metrics; the archive Stages also execute on Server.
This is deterministic technical acceptance, not an Eval or a quality result.

Run on Linux with local rootless Podman and an already installed digest-pinned
sandbox image. Use a disposable database with schema/database creation rights:

```sh
export CONTRACTOR_TEST_DATABASE_URL='postgres://.../contractor_test?sslmode=disable'
export CONTRACTOR_TEST_PODMAN_IMAGE='localhost/contractor-python@sha256:...'
make test-research-turn-e2e
python3 -B -m unittest discover -s tools/researchcycle -p 'test_*.py'
```

The target fails on unavailable prerequisites; it does not skip them. The
ordinary no-Podman process gate stays separate. The fixture follows the existing
sandbox policy and allocation release path; it does not install images, start a
live model or alter a deployed Runtime.
