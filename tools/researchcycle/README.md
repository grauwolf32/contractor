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
