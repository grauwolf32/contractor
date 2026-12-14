# F01 · Worker-designed measurements on historical Python code

This pilot asks whether two ways of choosing experiments can recover the
conditions for a real text editing regression. It stays inside a single Worker.
The research controller advances one step at a time using [field.py](field.py).
The ordinary Worker submits one concrete probe. The adaptive Worker names
three competing hypotheses, then supplies two to four checks and forecasts
under each hypothesis. [select_action](strategies.py) uses the same ranking,
separation and falsification code as the synthetic driver. The candidate pool
is already open. There is no initial memory to reread. One observation costs
one credit, including an uninformative one.

The driver returns the selected input, observed text and total count of line
breaks. Only that measurement enters the next rank. A repeated request for an
identical ordinal and payload reproduces the same result. A conflicting retry
is an error. Rejected proposals cost no observation credit but their model
tokens and elapsed time still count. A pure local transform can be recomputed
from the recorded prefix without performing external actions. This replay
protocol is unsuitable for side effects or changing observations.

## Reproduce the historical test

Use a checkout with the two historical commits available locally. A shallow or
squashed checkout may need a separate clone of the release history. The builder
fails when either object is missing. Run the same pytest case against the two
historical source trees. These commands create disposable directories outside
the checkout.

```sh
set -eu
evidence=$(mktemp -d)
fix=74e3cb7078076d5623b06752d3221b01f4195756
for side in before after
do
  revision="$fix"
  if [ "$side" = before ]; then revision="$fix^"; fi
  dest="$evidence/$side"
  mkdir "$dest"
  git archive "$revision" runtime | tar -x -C "$dest"
  git show "$fix:runtime/tests/test_edit_files_toolset.py" > "$dest/runtime/tests/test_edit_files_toolset.py"
  status=0
  (cd "$dest/runtime" && uv run --locked python -m pytest -o addopts="" -q \
    tests/test_edit_files_toolset.py -k test_append_separator_respects_leading_breaks_at_eof \
    --tb=short) > "$evidence/$side.log" 2>&1 || status=$?
  tail -5 "$evidence/$side.log"
  if [ "$side" = before ]; then
    test "$status" = 1
    grep -q '3 failed' "$evidence/$side.log"
    grep -q 'AssertionError' "$evidence/$side.log"
  else
    test "$status" = 0
    grep -q '3 passed' "$evidence/$side.log"
  fi
done
```

## Build and grade

The [host-only builder](field_case.py) copies the original nested text
transform bodies and the line helpers. Tiny wrappers replace storage and
supply legal line numbers. The Worker has no Git history, fixed code, test
suite or expected answers. Runtime prepares the uploaded artifact in the
workspace before any model calls. The Worker reads `problem.txt` and
`subject.py`. It supplies probe codes and edits `diagnosis.txt`. A successful
finish writes `report.json`. Only that file is published.

```sh
PYTHONPATH=tools/researchcycle python3 -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from field_case import OLD, FIX, package, trusted_subject, grade

with TemporaryDirectory() as work:
    package(Path(work) / "case.zip")
    before, after = map(trusted_subject, (OLD, FIX))
    print(grade(None, before, after))
PY
```

Grade the final rule with `grade(report["rule"], before, after)` after
validating the command history against the trace. Never import code from
a model output. Each hidden example has a real text payload with different
words, scripts and line terminators. Its label is the signed difference
in the number of line breaks between the original and fixed revisions.
A wrong sign incurs both a false positive and a false negative. Track lost
reports as missing positives. Keep the 69 unaffected combinations separate.
The single rule is a bounded Cartesian product of operation and input classes.
These examples share one underlying defect.

A correct rule and the accompanying causal diagnosis are separate outcomes.
Check whether the chosen interventions actually reproduce the symptom on
both entry points, show a negative control and support the explanation.
The pilot measures diagnosis. It does not award credit for an untested patch.
Do not infer the value of the selector alone from the two arms. The adaptive
arm also spends tokens on explicit hypotheses and forecasts.

## Server selection

Use the [two-stage Workflow fixture](../../internal/config/testdata/research-selection/workflows/research-turn.yaml)
as a binding example. The fixture's Worker forwards prepared forecasts to
`builder/check_report`. In the [separate delivery trial](../../docs/research/field-research-select-20261214.md)
GLM proposed them with [propose.py](propose.py), then published the file
through the ordinary Worker artifact tool. The helper packages these inputs
without picking an experiment or accessing a measurement.

```sh
# Run in a disposable copy of the experiment directory
python3 -B propose.py extra_join-tail_drop-head_drop ALN:201 ETL:210 ILL:311
```

`research-select@1` binds that exact output as `proposals`. Its only argument
is a literal `strategy`. The sample uses `adaptive`. Compare alternatives
on the same proposal bytes by pinning `explore_verify`, `discrimination` or
`falsification` on separate stages with distinct output bindings. The
`naive` reference requires a model and remains outside this operation.
[The contract](../../docs/spec/execution/server-operations.md#sop-r29)
defines validation, reasons and tie-breaking. [The single-stage fixture](../../api/testdata/server-operation-transforms.json)
starts directly with a prepared Project input. Both examples are test data.

The decision identifies a proposed experiment. No check runs automatically.
Only the downstream experiment driver can interpret the ID. It must handle
`stop`, validate the choice against its own allowed experiments and record
the measured value with the original prediction vector. For a subsequent
selection, move that check to `observations` with the new `observed` value,
remove it from `checks` and bind the next immutable proposal artifact.
No history or extra model interaction is implicit.

Run [the offline replay](field_replay.py) at the repository root with both
historical commits available. It tries all six input orders on the pinned
submission in [the parity fixtures](../../api/testdata/research-selection.json).
It evaluates the corrected revision only after the selections. Results
measure the first observable difference, without judging a final diagnosis.

```sh
python3 -B tools/researchcycle/field_replay.py
python3 -B -m unittest discover -s tools/researchcycle -p 'test_*.py'
go test -count=1 -run '^TestSharedResearchSelection$' ./internal/artifactops
# With CONTRACTOR_TEST_DATABASE_URL set to a disposable database
go test -count=1 -v -run '^TestSharedPostgresArtifactTransforms$/^research' ./internal/operations/transform
```
