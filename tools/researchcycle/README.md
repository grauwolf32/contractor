# Contractor research cycles

## Choosing an offline cycle on CUDA

The [X39 simulator](cuda/README.md) runs a bounded policy search on simulated
dependent sources. It freezes the choice before measuring held-out families.
Use its CPU replay and offline recount to check trajectories and rankings.

## Investigating a collection of files

Use [research-data@1](../../configs/workflows/research_data.yaml) for one
ordinary Run with a question and a ZIP. The agents choose what to test,
write and execute scripts on offline `math@2`, and pass a notebook between
fresh sessions. Both early stop and the third measurement lead to a separate
review. See the [launch guide](../../docs/guides/independent-data-research.md)
for the Project form, HTTP request and outputs. Hold back any data that must
remain unseen during exploration.

## Open questions

Start [research-open@1](../../configs/workflows/research_open.yaml) as an ordinary
Run. Bind two existing artifacts, a plain text `goal` (up to 4096 UTF-8 bytes)
and a `material` (UTF-8 plain text, Markdown or JSON, up to 32 KiB). Leave
parameters empty. JSON is treated as source text. No script in this directory,
precomputed questions or task-specific vocabulary is required.

The [role and tool guide](../../docs/proposals/0067-research-cycle.md#открытый-цикл-с-вопросами-worker)
describes the request flow. The Run returns `result`, with a sufficient
conclusion or an explicit insufficient judgement and a reason. The history
retains every provisional choice and the quoted source revision. Project
metadata is optional context. This Workflow does not publish Project claims,
read other Audits or allocate new Audit hypothesis IDs.

Choose [Hybrid](../../configs/workflows/research_open_hybrid.yaml)
(`research-open-hybrid@1`) or [Full LLM](../../configs/workflows/research_open_llm.yaml)
(`research-open-llm@1`) with the very same two inputs. The proposer freezes
two or three questions before each observation. Hybrid uses
[`select-question@1`](../../docs/spec/execution/server-operations.md#SOP-R46).
Full LLM chooses a position without editing predictions. The observer,
assessment, review and total budget are shared with Direct. Inspect each
`rN_ask/decision` for the menu or stop, then `rN_select/decision` for the
committed question. Direct commits its question immediately.

[Direct version 2](../../configs/workflows/research_open_v2.yaml)
(`research-open@2`) keeps the same inputs and budget. Both early review
and review after the last turn use [inquiry_review@2](../../configs/agent-templates/inquiry_review_v2.yaml).
The Reviewer calls `finish_inquiry` alone. After verifying the saved revision,
Runtime returns a short receipt without asking for closing prose. Read
`result` for the decision, reason and citations. A refusal to pick a winner
is a valid review. Direct, Hybrid and Full LLM version 1 retain the original
Reviewer. [Hybrid version 2](../../configs/workflows/research_open_hybrid_v2.yaml)
and [Full LLM version 2](../../configs/workflows/research_open_llm_v2.yaml)
use the same verified review as Direct version 2. Keep the same Reviewer
version at both exits of every Workflow.

The other comparisons below use historical, closed inputs.

## Checking translations against known facts (G32)

Study design and outcomes (`.local/docs/research/glm-translation-check-20261215.md`).
The offline replay checks the six library comparisons, shared questions,
paired admission decisions, model usage and the post hoc direct rule coverage.
Only the evaluator receives hidden labels. Replaying a different translation
does not create new Server observations.

```sh
data=.local/docs/research/evals-map/evidence/glm-translation-check-20261215.json
python3 -B tools/researchcycle/field_preflight_replay.py "$data"
```

## Historical regressions with GLM (G31)

Study design and outcomes (`.local/docs/research/glm-regression-cycles-20261214.md`)
cover four cycles. `field_cycles.py` defines the external policy for a direct
Worker, a tree with a fixed question order, a tree with Server-selected checks
and conditional reopening. Only the evaluator sees the hidden labels.
`regression_replay.py` checks the recorded decisions, receipts and scores offline.
Each policy bears the full cost of any shared stages it uses. The supplemental
direct Worker comparison has a separate denominator.

```sh
data=.local/docs/research/evals-map/evidence/glm-regression-cycles-20261214.json
python3 -B tools/researchcycle/regression_replay.py "$data"
runtime/.venv/bin/python -B tools/researchcycle/field_regressions.py --verify "$data"
```

The second command requires local Git history and Runtime dependencies. It
runs the functions from the pinned revision pairs on the recorded inputs.
Neither command submits new Runs or calls a model.

## Common research cycle

The [reference architecture](../../docs/proposals/0067-research-cycle.md#опорная-архитектура)
describes the four purposes of a research step and the responsibilities of
Server, Workers and Skills. In the Workflows below, the Reviewer gives a final
judgment. An insufficient judgment ends that Run.

### Simple and Adaptive

Choose [research-simple@5](../../configs/workflows/research_simple_v5.yaml) or
[research-adaptive@5](../../configs/workflows/research_adaptive_v5.yaml) for **one
ordinary Run per strategy**. Use these same three exact JSON inputs for both.

| Binding | Example input | Responsibility |
|---|---|---|
| `state` | [Empty pool](testdata/research-pair/state.json) | Goal, digest of the exact source bytes, empty history and an initial `explore` target with revision |
| `source` | [Visible material](testdata/research-pair/source.json) | Public background and ordered checks with IDs, wording, origin groups and typed outcomes. Omit measurements. |
| `measurements` | [Private readings](testdata/research-pair/measurements.json) | At most 24 entries keyed by check ID. Repeat the exact group and question in each entry. Put only that question's material in its entry. Keep grading answers outside the Run. |

Select the Workflow by its full name and version, use empty parameters and
bind the three inputs as `application/json`. To switch subjects change the
inputs and recompute `sourceDigest` as `sha256:` followed by the lowercase
hex digest of the uploaded source bytes, including any final newline.
Keep each input below 32 KiB. See [how the two strategies share components](../../docs/proposals/0067-research-cycle.md#simple-и-adaptive-на-общих-компонентах).

Both graphs use one `select-action@1` selection, one call, then one
`apply-action-result@1` per completed action. Simple prefers search on turn
zero, then verification in menu order. Adaptive prefers an available
split over a common prediction. Both can call
[research-search@2](../../configs/workflows/research_search_v2.yaml) for
`explore` or `refine`. The author uses
`record_research_draft`. The interpreter uses `record_research_candidates`
with rule, assumptions, scope and one forecast per public check. Use
`{"check":"morning","value":true}` for a concrete forecast. For a gap,
give `unknown` or `outside` with a short explanation instead of `value`.
The first action freezes the complete public menu. Later proposals add
columns to that menu. [research-measure@3](../../configs/workflows/research_measure_v3.yaml)
exposes only the selected measurement. Its observer reads the question,
material and typed options with `read_research_options`, then calls
`record_research_choice` with a reason and the exact `option_id`. Omit the
ID if the material is missing or ambiguous. IDs belong to one invocation.
[Runtime](../../docs/spec/artifacts/artifact-store.md#ART-R154) resolves the
value, binds the output and constructs the action document. For example,
the string `"false"` and the Boolean `false` have separate options.

[research-simple@4](../../configs/workflows/research_simple_v4.yaml) and
[research-adaptive@4](../../configs/workflows/research_adaptive_v4.yaml)
use [research-measure@2](../../configs/workflows/research_measure_v2.yaml)
and explicit scalar arguments. The paired comparisons (`.local/docs/research/typed-readings-20261215/observe.md`)
support choosing the @5 callers with `research-measure@3` when exact types matter. The reviewer and decision
policy are unchanged.

New questions have
evidence reliability. Scope and origin labels depend on the input producer. A matching label alone
cannot prove source independence.

At most three actions precede an independent Reviewer invocation. Its
[review](../../docs/spec/artifacts/artifact-store.md#ART-R153) is
`outputs/result`. Follow `state.ref` in the same Run and verify
`state.digest`. Look up `observations` by check ID on that revision.
A model may return `insufficient` even with a sole survivor. A failed
review has no such meaning. The accounting limit is 262144 tokens with
65536 protected for verification. Each modeled Stage requests 32768,
including the Reviewer. A provider overrun can prevent final delivery.
The workflow does not adopt findings or use the specialized coverage gate.

For the scripted demonstration, prepare the Runtime and a **disposable**
test database as in [testing](../../docs/testing/README.md), then run

```sh
go test -tags=e2e ./tests/e2e -run '^TestResearchPairAcrossProductionProcesses$' -count=1
```

With fixed drafts, forecasts and responses, Simple asks about Monday
first and Adaptive asks about Saturday first. Both read both answers.
A separate inconclusive case exercises the early exit. This test checks
routing, isolation and handoff. It cannot establish model quality.

### Compare Reviewer views on a pinned state

For a standalone check, bind only the exact final JSON `state` to
[research-review@1](../../configs/workflows/research_review_v1.yaml).
The Reviewer sees the original list of observations. Each entry is an
answer even when its value is false, zero or a string. An absent entry
means the question has no reading. An unknown forecast is separate.

[Version 2](../../configs/workflows/research_review_v2.yaml) calls the answer
`measuredValue`. [Version 3](../../configs/workflows/research_review_v3.yaml)
attaches a measurement to each question and marks availability explicitly.
[Version 4](../../configs/workflows/research_review_v4.yaml) explains the
original field in the instructions. All four publish the same review format.
The paired comparisons (`.local/docs/research/typed-readings-20261215/review.md`)
did not justify changing the Reviewer in Simple or Adaptive.

[Version 5](../../configs/workflows/research_review_v5.yaml) and
[version 6](../../configs/workflows/research_review_v6.yaml) use the
G34C objective on the same input. Version 6 first runs
`compare-predictions@1` on the single state. Each evidence row gives
a check ID, origin, measurement availability, the recorded reading
reference when available and one assessment per version in column order.
The Reviewer still sees the original typed values and decides whether
to abstain. A shared table digest only identifies the table. To try both
use [the same state bytes](../../api/testdata/research-cycle/review-state.json)
as the sole input. The first four observations match one candidate.
The fifth condition has no measurement. See the comparison plan (`.local/docs/research/glm-review-table-20261215/PLAN.md`).

[Version 7](../../configs/workflows/research_review_v7.yaml) selects
`typed_comparison` for the same Server result, goal, tools and grant as
version 6. The Reviewer receives ordered rows. On each row, check
`measured` before reading `reading.observed`. Each `forecasts` entry
uses an exact version key, a status and a typed value or explanation.
For example, `{"integer":0}` conflicts with `{"string":"0"}`.
The supplied groups do not certify independence. Use the same state
for a paired comparison. Publication still cites observed IDs.

### Separate registry path

The `research-cycle@2` profile selects a single pinned seed. Set the family
`parent` to the seed alias from the Program. Refinements must name their
local parent. A detached branch is rejected before saving, so submit the
complete corrected package. An empty proposal remains valid.

Use the same path for each subject. Only the inputs and the method for
obtaining an observation change. Each handoff below is explicit. The Audit
ends after authoring. Prediction and comparison are ordinary Project Runs.

| Step | Exact inputs | Result |
|---|---|---|
| [research-cycle@2](../../configs/audit-profiles/research_cycle.yaml) | `material` as text/plain or application/json, `vocabulary` as application/json | Accepted versions and parent links in one Project Audit |
| [research-predict@3](../../configs/workflows/research_predict_v3.yaml) | Project `selection` for this Audit, the same `vocabulary`, `menu` without measurements | `tree` containing `contractor.research.table.v1` |
| [research-compare@3](../../configs/workflows/research_compare_v3.yaml) | Exact `tree` and a Project `selection` of retained measurements | `comparison` suggesting a check, clarification, expansion or stop |
| Continue | Acquire the selected measurement separately, retain its source through `fact` or `evidence` and compare the same table with the full updated selection | A new comparison with one contribution per observed question |

### One bounded Run

For a self-contained example select the **Workflow**
[research-cycle@2](../../configs/workflows/research_cycle_v2.yaml). The Audit
profile with the same name above has its own inputs and lifecycle. Supply
the exact bytes of [source](../../api/testdata/research-cycle/source.json)
and [state](../../api/testdata/research-cycle/state.json) as two JSON inputs
named `source` and `state`. Changing source bytes, including whitespace,
requires updating `sourceDigest` in state. The goal and observation vocabulary
belong to the inputs. The server makes no assumptions about signal colors.

The first turn offers `first` to propose alternatives. For a new pool the
proposal must include a check with predictions for each new local key.
The server exposes each new row to `second` for a reading. The producer
contract is in the [action instructions](../../configs/instructions/research-action-v1.md).
The source is shared here, so this is a protocol example. To measure
forecast accuracy separately, withhold answers from the proposal Worker.

The Workflow allows four turns. It sets an accounting allowance of 131,072
tokens with 32,768 protected for verification. Each selected Worker requests
32,768. The provider may report a higher spend. Server operations cost zero
model tokens. `outputs/result` is a terminal abstention with the exact last
`state` reference, including its revision. Follow `history[].trace` for the
accepted result, prior state, reading assessment and balance after each
action. An execution error leaves no invented observation or abstention.

### Hypothesis tree

Author [the vocabulary](../../api/testdata/research-table/vocabulary.json)
with the research goal, field types and allowed outcomes. Keep future answers
separate. Two [producer Runs](../../configs/workflows/research_branch.yaml)
share the material and vocabulary. One looks for an explanation and the
other for an alternative or exception. Each can submit a family under the
structural `root` and up to two refinements using local parent aliases.
Neither role is assigned a domain field. A family can remain open.

### Compile registry hypotheses before observing answers

After the Audit settles, create a Project JSON artifact of this form with
the actual ID and revision. Field names must agree with the vocabulary.

```json
{
  "schema": "contractor.research.registry-selection.v1",
  "auditId": "audit_dispatch",
  "auditRevision": 14,
  "fields": {"zone": "Delivery area", "urgent": "Priority service requested"}
}
```

Pass it as `selection` together with the original vocabulary and a
[menu](../../api/testdata/research-table/menu.json). The interpreter receives
the [registry snapshot](../../api/testdata/research-table/registry.json)
and vocabulary. The [tool](../../runtime/src/contractor_runtime/toolsets/text_artifacts/rules.py)
takes one judgment per version and publishes [rules](../../api/testdata/research-table/rules.json)
on the final answer. For example, “For local shipments only, urgent parcels
go by air” gives this call.

```json
{
  "key": "H4",
  "applies_if": [{"field": "zone", "op": "eq", "value": "local"}],
  "cases": [{"when": [{"field": "urgent", "op": "eq", "value": true}], "expect": "air"}]
}
```

For local standard shipments the prediction is unknown. A remote shipment
is outside scope. Neither counts as a contrary prediction. A document
state can instead depend on `reviewers ge 2` or `language eq "fr"` using the
same tool and operations. Strings, signed 32-bit integers and booleans are
distinct. Unsupported conditions stay open with their reason.

### Compare and repeat

Check `outputPublications` on the prediction Run. When `tree` is
`published`, use the exact `target` (including its revision) at
`outputs/tree` as the comparison's `tree` input. No second upload is needed.
Hash that revision's original bytes with SHA-256. Supply this Project artifact
as `selection`, substituting the actual digest.

```json
{"schema":"contractor.research.selection.v1","treeDigest":"sha256:<table hash>","facts":[]}
```

The comparison Run can publish `outputs/comparison` for review in the
same way. Both publications only create missing outputs. If the Run reports
`already_present` or `failed`, the destination cannot identify its result.
Use the Run's exact output for review. To reuse a new table in that case,
save its original bytes under a fresh Project name and pin that revision.

For the shipping example the first choice is `priority`. H2 and H4 predict
air, H3 predicts road. This splits two pairs. H1 supplies no prediction.
After independently obtaining a result, retain a JSON material such as

```json
{"schema":"contractor.research.answer.v1","treeDigest":"sha256:<table hash>","id":"priority","observed":"air"}
```

Only a Project receipt can satisfy this predeclared hard check. A noisy
check can also use accepted Audit evidence. For a second comparison put the
retained references in the selection. Omit `audit` if there are no Audit
measurements. All digests refer to exact retained bytes.

```json
{
  "schema":"contractor.research.selection.v1",
  "treeDigest":"sha256:<table hash>",
  "facts":[{"receiptId":"<receipt>","sourceDigest":"sha256:<priority material>"}],
  "audit":{
    "auditId":"<audit>","executionId":"<execution>",
    "evidence":[{"recordDigest":"sha256:<record>","sourceDigest":"sha256:<routine material>"}]
  }
}
```

With only the hard air observation H3 is excluded and the next check
is `routine`. With an additional `routine` answer the next choice is
`remote` from a fresh group. A corrected selection can restore a version.
Keep the full selection for each turn. Repeating the same observation
does not strengthen it. A changed table needs a new binding. A digest
alone cannot establish chronological order or justify a final verdict.

See [comparison semantics](../../docs/spec/execution/server-operations.md#SOP-R36),
[the multi-turn tests](../../internal/artifactops/research_table_test.go)
and [the process test](../../tests/e2e/research_hierarchy_process_test.go).
The separate binary Workflows and the original order profile are no longer
shipped. Their fixed Server operations and historical studies have separate
contracts. The following sections describe offline experiments.

## Historical counting experiments

The simulator calls [simulate](experiment.py). The offline Python Worker calls
[check.py](check.py) in its disposable workspace. Both call the same
[decide](policy.py) with the same projection of visible data. For a separate model-free Workflow Stage that compares Worker forecasts,
see [the Server selector](field.md#server-selection). The Audit continuation
contract is independent. See [StrategyReplay](../strategyreplay/README.md).

The Worker designs a graph and edits a short text file. Only data crosses that
boundary. The research driver chooses actions, issues observations from a
frozen table and publishes a replayable decision record. The final choice
can differ from the initial leader. A tie yields no prediction.

For a variable action budget and a model-directed control, see the
[five research strategies](strategies.md).

## Decision contract

A candidate ID identifies one hypothesis. A fact is a weighted response plus
the predictions available for that input. Its origin identifies a particular
measurement, so a copy of that same fact contributes once. Two independent
measurements have distinct origins even when the input is identical. A
conflicting reuse of an origin is invalid. The policy does not infer a
correlation model from those IDs.

1. Rank by ascending weighted disagreements, using ID only for ordering ties.
2. With two credits remaining, `fit` opens additional candidates when the
   best penalty is at least two. `always` and `never` are the controls.
   Expansion costs a credit and retains the old candidates. The driver
   recomputes predictions on the same recorded observations for the new pool.
3. With an observation available, `first` follows a fixed schedule. `separate`
   prefers an input that distinguishes the leading pair, then the greatest
   number of separated pairs. Ties use the visible input order. Each observation
   costs one credit. A repeated origin is unavailable.
4. Stop on exhausted credits or exhausted useful questions. Return the unique
   leader or abstain on a tie. A forced schedule may spend an observation on
   an uninformative input, which is essential to measuring a weak control.

Two to four candidates, at most eight initial facts and sixteen questions per
choice bound the computation. Each of the two actions and the final decision
has a visible snapshot. The policy receives no answer table, hidden candidate
predictions, truth labels or future response weights.

## Run locally

Run from the repository root with Python 3.13 or later.

```sh
python3 -B -m unittest discover -s tools/researchcycle -p 'test_*.py'
PYTHONPATH=tools/researchcycle python3 -B - <<'PY'
from experiment import simulate
from test_policy import project

fixture = project()
for mode in ("fit", "always", "proposed", "separate"):
    report = simulate(fixture, mode, fixture["allowed"])
    print(mode, [e["decision"]["kind"] for e in report["events"]], report["winner"])
PY
```

For the real Worker, package `policy.py`, `experiment.py` and `check.py` byte
for byte with `world.json` (the frozen project), `brief.txt` (the public
assignment) and `query.txt` containing `PENDING`. The model may read only
`brief.txt` and `query.txt` and may edit only `query.txt`. Verify these
restrictions using debug traces. The answer table is in the workspace.
The visibility check is a research protocol and provides no file isolation
between files of one allocation.

A proposal lists forward edges as two-digit tokens. For the test fixture,
`01 02 03 12 13 23` proposes all forward edges on four ordered vertices.
Invoke `python3 -B check.py proposed`. Exit 2 rejects a malformed proposal
before an observation is delivered. Exit 0 permits publication of the
unchanged `report.json`. The single-writer sandbox returns the same receipt
on retry and rejects a different input after publication. Replay recomputes
the full trajectory, checks the exact policy and driver fingerprints and
compares the complete report. A valid file alone does not establish a correct
prediction.

In the graph driver, `always` and `fit` keep the final source fixed, `proposed`
and `random` fix expansion and vary the final question. `separate` and `never`
are offline controls. This lab assumes a small closed family and treats
weights as penalties. These weights are not calibrated probabilities.

For a real text regression with model-designed probes and a private oracle, see the
[historical field pilot](field.md).

[Isolated producer collection and exact Run handoff](collection.md) documents the bounded technical driver and process fixtures.

[Two measured Workflow turns](turn.md) documents the finite text driver and Linux Podman process fixture.

## Two binary questions

In G07 (`.local/docs/research/glm-binary-questions-20261214.md`) a model chooses
two distinct labels from eight DAGs. For each graph the possible counts are
shortest paths, all paths, maximum edge-disjoint paths and longest paths,
in that order. Only parity is observed. A perfect pair assigns a different
two-bit code to each of the four rules. The offline control in
[binary.py](binary.py) ranks all 56 ordered pairs by the number of distinct
codes and keeps the first maximum in label order. It reads no answers.

Package the same files as above, replacing the entry point with
`binary_check.py` and adding `binary.py`. The model replaces `PENDING` with
two graph labels such as `B F`. Run `python3 -B binary_check.py deferred` or
`python3 -B binary_check.py early`. The world contains four binary
`predictions` per label, one bit in `answers` per label and a Boolean `copy`.
Labels A through H identify graphs, I the initial observation and P the
reserve observation. The rule letters A through D are a separate namespace.
The original bit I may be wrong. Its optional copy has the same origin.
The holdout graphs and true rule stay outside the allocation.

Each arm has three credits. The driver takes one leading action and passes
the remaining two credits to the shared policy with a fixed question order.
In `early`, expand from two rules to four, then observe both chosen graphs.
In `deferred`, observe the first graph, then expand if the original two
rules tie or both have a disagreement. Observe the second graph in either
case. If no expansion was purchased, spend the last credit on P. Offline
`late` always expands after the first observation and `never` always keeps
the two initial rules. On the same pair, `early` and `late` must produce the
same result. Timing can matter here only by changing whether to expand.
The two graphs are proposed together, so this lab cannot measure a model
choosing the second graph in response to the first bit.

```sh
PYTHONPATH=tools/researchcycle python3 -B - <<'PY'
from binary import simulate
from test_binary import world

for mode in ("early", "deferred", "late", "never"):
    result = simulate(world(), mode, "A B")
    print(mode, result["expanded"], result["winner"])
PY
```

## Authoring business rules

G12 (`.local/docs/research/glm-business-alternatives-20261214.md`) tests
generation separately from selection. The two arms use identical source
archives. A Worker reads a fictional operations note and six labeled examples
from `calculator.py`. It can submit one or two expressions in `free`, and
must submit two in `pair`. Alternatives must disagree on at least one of the
32 flag combinations. The external reviewer checks that the assignment and
the declared mode match. The model sees no catalog of candidate rules.

The offline fixture contains [business.py](business.py),
[business_check.py](business_check.py) renamed to `check.py`, [experiment.py](experiment.py),
[policy.py](policy.py) and the input document. A minimal submission looks like this:

```python
MODE = "pair"


def solve(A, B, C, D, E):
    return A and (B or C) and not D


def alternative(A, B, C, D, E):
    return (A and B or C) and not D
```

The only permitted computation is `python3 -B check.py`. The checker reads the
submitted file as data, capped at 8 KiB. It accepts a limited syntax tree
of at most 192 nodes and evaluates masks for the five flags with Boolean
operators. It neither imports nor executes submitted code. Unsupported
syntax or equivalent alternatives exit with code 2 before publication.
The single-writer fixture reuses an identical result and rejects a different
submission after success. The Worker publishes the unchanged `report.json`.
Compare the input digest, arm, tool trajectory and all predictions in replay.

History and later checks have one vote each. The reviewer scores the
submitted rules against the same recorded observations, with no additional
model calls. It abstains on a tie, an empty submission or more than one
disagreement for the leader. All four check outcomes, the eight evaluation
examples and the true function stay outside the allocation. A missing decision
costs eight missed predictions. Track full truth-table recovery independently
from correctness on those eight examples.

Run `python3 -B -m unittest discover -s tools/researchcycle -p 'test_business.py'`
from the repository root to exercise the packaged checker and external scorer.

## Revising proposals after new observations

G13 (`.local/docs/research/glm-revision-feedback-20261214.md`) starts from
each delivered G12 proposal. Both review arms get the same memo, six
historical cases, two old formulas and four more labeled cases. The raw
view lists the four inputs and outcomes. The marked view also lists each
old prediction and flags mismatches. [feedback.py](feedback.py) computes
these marks from the two old formulas. Its formatter takes no oracle or
holdout as input.

The archive contains both review files. The assignment names one of them.
Trace verification compares the text shown with the frozen document and
the named review. A missing review, a successful read of the other file
or any unauthorized command invalidates the run. This is a measurement
protocol. The files are in one sandbox, so the protocol depends on the
recorded tool calls. The final Worker output passes the unmodified G12
checker with MODE set to "pair". It must include two distinct formulas.
Old formulas can be retained. No evaluation outcomes are sent back to
the Worker.

The unchanged G12 scorer sees all ten recorded cases. Its selection
score is in-sample for the revision. Estimate quality on the eight hidden
inputs and separately on the fourteen remaining inputs. Keep equality
on the entire 32-row truth table separate from either measure. The exact
rule can remain in the pool and still fail selection. Record a delivery
failure separately from removing a correct rule.

A secondary replay calls for revision only if each old formula disagrees
with at least one of the ten observations. The condition in
`feedback.disputed` uses neither the withheld answers nor the true rule.
Reusing the old state costs no further tokens. Compare the same number
of revisions allocated without this signal, globally and within each
document. These are counterfactuals on saved runs, not additional trials.

Run the fixture tests from the root with
`python3 -B -m unittest discover -s tools/researchcycle -p 'test_feedback.py'`.
