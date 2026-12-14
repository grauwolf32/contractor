# A shared decision for counting experiments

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

## Hypothesis tree

Use the opt-in [research-rule-tree@1](../../configs/audit-profiles/research_rule_tree.yaml)
AuditProfile to study a shop's bonus rule. Upload the
[example](../../configs/fixtures/bonus-rule-examples.txt) as a Project artifact
of type `text/plain`. Create an Audit with this profile and bind the exact
artifact as `material`. The profile also accepts a JSON document. A collected
list can be supplied explicitly in this slot.

The pinned alias `root` represents a possible dependency on amount or membership.
Two initial tasks use [research-rule-branch@1](../../configs/workflows/research_rule_branch.yaml).
One examines the amount boundary. The other examines membership and its
interaction with amount. Both see the same material and root. They run in
separate Runs subject to normal admission. No workflow spawns another producer.

For example, the amount Worker can supply this object as the encoded
`hypotheses_json` argument to `submit_hypothesis_proposals`, with `work_json`
set to `[]`.

```json
{
  "family": {
    "parent": "root",
    "statement": "A threshold on the order amount explains the bonus.",
    "scope": {"variable": "order amount"},
    "grounds": "99 has no bonus and 101 does. Membership also varies."
  },
  "inclusive": {
    "parent": "family",
    "statement": "The bonus starts at 100 inclusive.",
    "scope": {"variable": "order amount"},
    "grounds": "Predict a bonus at 100. That outcome has not been observed."
  },
  "exclusive": {
    "parent": "family",
    "statement": "The order amount must exceed 100.",
    "scope": {"variable": "order amount"},
    "grounds": "Predict no bonus at 100. Keep membership fixed for the test."
  }
}
```

Open the Audit assertions to see the accepted branches. For example, `H7@2`
denotes revision 2 of the seventh assertion admitted to this Audit. Ordinals
depend on admission order. Each producer may use the same local aliases.
Server resolves `parent` to an exact ID and revision. The displayed parent
stays at its original revision after an edit. A root omits `parent`.

The profile permits two producer Runs and seven hypotheses including the
authored root. Instructions request up to three proposals per Run. Only the
overall limit is enforced by the Audit. A valid empty branch is possible.
This profile collects explanations and forecasts. It does not reveal the
unknown outcome, accept a winning rule, perform an automatic join or run the
four strategy comparisons. A parent gives no extra vote.

## Compile registry hypotheses before observing answers

Use [research-forecast@1](../../configs/workflows/research_forecast.yaml) in
the same ordinary Project as the Audit. It reads the accepted registry once,
runs a single interpreter Worker and calculates the forecasts on Server.
The model sees the field vocabulary and one statement with scope at a time.
The checking inputs stay in the Server stage. Keep answers out of the
statements, field descriptions and menu.

Bind two exact JSON inputs. Use [the example menu](../../api/testdata/research-forecast/menu.json)
as `menu`. For `selection`, substitute the actual Audit ID and current numeric
Audit revision in this example and bind the original Project artifact.

```json
{
  "schema": "contractor.research.registry-selection.v1",
  "auditId": "audit_shop",
  "auditRevision": 12,
  "fields": {
    "amount": "Integer order total",
    "member": "1 for members, 0 otherwise"
  }
}
```

The registry must be a complete single-root tree of 1–16 accepted versions.
Every parent must still be present at the pinned revision. Missing parents
or overflow require a different selection. Server preserves the link and
assigns each card its Audit ordinal. It does not expose storage IDs or
earlier evidence to the interpreter through the card.

For the [example registry](../../api/testdata/research-forecast/registry.json)
these are the native tool arguments for H4 after the earlier cards.

```json
{
  "key": "H4",
  "terms": [
    {"field": "amount", "op": "ge", "value": 100},
    {"field": "member", "op": "eq", "value": 1}
  ]
}
```

The Worker calls `next_hypothesis()` to begin, then `record_rule` or
`leave_open` per card. The latter accepts a key and a short reason. The
tool returns progress and the next card. Runtime saves the complete
[rules](../../api/testdata/research-forecast/rules.json) on the last answer.
The fixed input binding is `registry` and the saved binding is
`interpreter/rules`. See [ART-R150](../../docs/spec/artifacts/artifact-store.md#ART-R150).

Inspect the primary output schema. Only `contractor.research.tree.v1` can
be used as `tree` below. For the example the ordered columns are H2, H3
and H4 and the rows are `100`, `110`, `101`. H1 remains structural. Node names
carry a digest suffix so a changed menu cannot reuse old readings by ID.
Freeze the exact tree before requesting answers. The separate subsequent Run
needs its own selection of retained measurements. If every interpretation
is open the output is `contractor.research.open.v1`. Inspect the saved
reasons, clarify the source text or vocabulary and start a fresh translation.
The [Server contract](../../docs/spec/execution/server-operations.md#SOP-R33)
describes the limits and the distinction between an open result and an error.

## Prioritize branches on Server

Use the standalone [research-frontier@1](../../configs/workflows/research_frontier.yaml)
Workflow to choose which branches to examine next. It runs one Server
operation without a model. Bind the following exact JSON files as Project
artifacts of type `application/json`.

| Input | Bonus-rule example |
| --- | --- |
| `tree` | [Branches, forecasts and error assumptions](../../internal/artifactops/testdata/frontier/tree.json) |
| `facts` | [Verified order below the threshold](../../internal/artifactops/testdata/frontier/facts.json) |
| `evidence` | [Two reports from one ledger](../../internal/artifactops/testdata/frontier/evidence.json) |

The four columns represent an inclusive amount threshold, a strict amount
threshold, membership alone and membership with the inclusive threshold.
A member below the threshold received no bonus. That fact excludes the
membership-only rule. Its child remains eligible, so the membership branch
can still rank first. The ledger may contain a common error. The first
frontier activates `member` then `amount` with three distinct classes.

For another Run keep the tree and facts and bind [updated evidence](../../internal/artifactops/testdata/frontier/updated.json)
instead. It includes both original readings and a fresh independent answer.
The `amount` branch now covers 971662 millionths and alone exceeds the
example target of 950000. These rates are illustrative model inputs.
A fraction of the remaining model weight cannot establish a conclusion.

Keep the full forecast table and cumulative readings for every new decision.
Identical copies of a reading use its original ID. Group dependent readings
under their shared source. Only place a confirmed constraint in `facts`.
After a deliberate tree change compute the new digest over its exact file
bytes and revalidate every reading against its question before rebinding it.
Changing the digest by itself cannot establish that the predictions were
made before measurement.

The Workflow consumes a normalized projection. It does not import prose
or traverse an Audit registry. When projecting an Audit, map each exact
hypothesis revision to a distinct local ID and preserve the original
links. Use separate stages for any follow-up question or revision.
See [SOP-R31](../../docs/spec/execution/server-operations.md#SOP-R31)
for the ranking, assumptions and limits.

## Prepare a frontier from fact and evidence

Use the two-stage [research-frontier@2](../../configs/workflows/research_frontier_v2.yaml)
Workflow in a Project when observations have already been retained. Pin the
[tree](../../internal/artifactops/testdata/frontier/tree.json) before observing
any answers. A Worker can submit branches through `audit-proposals@1` and
read selected prior checks through `read_hypothesis_results` when enabled.
The [example author](../../configs/agent-templates/research_rule_author.yaml)
only submits proposals. Use the forecast Workflow above or supply the exact tree yourself.
The preparation operation only resolves measurements.

Store each answer in its own exact `application/json` material. For the
unmodified bonus example the first measurement is

```json
{
  "schema": "contractor.research.reading.v1",
  "treeDigest": "sha256:866c49c94a95bef525f2350226779e04cd396227eb344104f452a2766173d511",
  "id": "member_low",
  "observed": 0
}
```

For the other two materials change the ID to `ordinary_at` and
`ordinary_over` respectively. Keep the two zero answers and the digest.

1. Select the first two materials in a Project `fact`. Keep its `receipt_id`
   and the digests of the selected revisions. The shared intake represents
   this as a published informational submission. Other informational
   submissions must meet the same material requirements.
2. Select the last two materials in one Audit `evidence` call. Wait for
   `persistence=accepted`. Keep the Audit and execution IDs, the record
   digest from `material.digest` and the matching digests from `sources`.
3. Replace the placeholders below with those returned values. Store the
   selection in the same Project. Bind its original Project revision as
   `selection` and the exact forecast file as `tree` in an ordinary Project
   Run. Both inputs are JSON. A Run-local selection cannot grant access.

```json
{
  "schema": "contractor.research.selection.v1",
  "treeDigest": "sha256:866c49c94a95bef525f2350226779e04cd396227eb344104f452a2766173d511",
  "facts": [
    {"receiptId": "<receipt>", "sourceDigest": "<member_low digest>"},
    {"receiptId": "<receipt>", "sourceDigest": "<ordinary_at digest>"}
  ],
  "audit": {
    "auditId": "<audit>",
    "executionId": "<execution>",
    "evidence": [
      {"recordDigest": "<record digest>", "sourceDigest": "<ordinary_at digest>"},
      {"recordDigest": "<record digest>", "sourceDigest": "<ordinary_over digest>"}
    ]
  }
}
```

The [PostgreSQL example](../../internal/auditservice/research_prepare_postgres_test.go)
runs both stages and replays them. `research-prepare@1` emits one constraint
and two noisy readings. The shared answer counts once. The existing
`research-frontier@1` operation returns the same ordering as the manual
example. The two tables are intermediate artifacts. A conflict rejects
both tables. An unanswered question contributes nothing.

Use `facts: []` for Audit-only input. Omit `audit` for Project-only input.
Select at most 24 materials total from the Project and one Audit execution.
Only a Project receipt can supply a predeclared hard constraint. Use a
separate question for a genuine independent observation. See
[SOP-R32](../../docs/spec/execution/server-operations.md#SOP-R32) for the
strict formats, access checks and size limits.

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

In [G07](../../docs/research/glm-binary-questions-20261214.md) a model chooses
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

[G12](../../docs/research/glm-business-alternatives-20261214.md) tests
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

[G13](../../docs/research/glm-revision-feedback-20261214.md) starts from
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
