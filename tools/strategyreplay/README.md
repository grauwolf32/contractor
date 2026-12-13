# Replay one continuation decision

The Server calls [Decide](../../internal/auditstrategy/decision.go) directly.
An offline Python simulation can call the same package through this local
binary. Use a binary built from the same Git revision as the Server under
comparison. Record the revision with the experiment. No Server, database,
network or model is required for replay.

From the repository root, run the following example.

```sh
mkdir -p .local
go build -o .local/strategyreplay ./tools/strategyreplay
PYTHONPATH=scripts python3 - <<'PY'
from strategy_replay import StrategyReplay

header = {"hasNew": True, "remainingTasks": 1, "remainingRuns": 1}
with StrategyReplay(".local/strategyreplay") as policy:
    gate = policy.decide({"gate": header})
    if gate["kind"] == "prepare":
        decision = policy.decide({"select": {
            "header": header,
            "wantsResults": True,
            "new": [{"taskID": "table-1", "ordinal": 1, "gapCode": "absent-column"}],
            "previous": [],
            "occupied": {"materials": [], "documents": []},
        }})
        print(decision)
PY
```

This returns `continue` for `table-1` through ordinal 1 with an empty
`results` array. The observation only records a gap. The simulator owns
acceptance, charging and the next snapshot. Repeating the request has no
effect on those values. Keep hidden state, labels and future observations
outside the input.

## Local protocol

Each UTF-8 JSON line holds one request. The [Python adapter](../../scripts/strategy_replay.py)
wraps a single snapshot with `schemaVersion=1`, `policyID="continuation"`,
`policyVersion=1` and `parameters={}`. Supply only the visible fields in the
example. The two permitted snapshots are independent.

* `gate` returns `prepare`, `stop(no-new-work)` or `stop(task-budget-exhausted)`.
  Only prepare the input descriptors after `prepare`.
* `select` repeats the gate and may additionally return
  `stop(material-budget-exhausted)` or `continue(ids, results, through)`.
  Supply the ordinary exact material descriptors for `result`, occupied
  `materials` in MaterialBudget order and set `documents` in input slot order.
  Each result or gap belongs to one eligible Task. Use increasing ordinal
  order in both windows with all previous rows before the first new one.
  Ordering and accounting follow [HG-R19](../../docs/spec/audits/hypotheses.md#HG-R19).

A valid response contains `requestDigest` (SHA-256 of the canonical request)
and `decision` (kind and its associated fields). The adapter verifies the
digest and response structure before returning the decision. A bad input
line yields `{"error":"invalid-input"}`. Framing overflow or I/O failure
ends the process. [LIM-ACT-7](../../docs/spec/platform/limits.md) bounds
the request and reply. One client issues serial calls on local POSIX pipes.
Its per-call I/O timeout defaults to 10 seconds. Failures close and reap
the child and abort the comparison. No Python policy takes over.

## Parity

Run both checks from the same checkout.

```sh
go test -count=1 -run '^TestContinuationStrategyFrozenPrefix$' ./internal/auditservice
python3 -m unittest discover -s scripts -p 'test_strategy_replay.py'
```

The [table fixture](../../internal/auditstrategy/testdata/table.json) fixes
canonical request and complete decision hashes for the 33-row example.
Both tests reconstruct the exact table, including distinct sources with equal
bytes. One occupied slot leaves room for 1–31. Rows 32 and 33 then admit
history 3–31 with `through=33`. Without the results role only 32 and 33
remain. Keep the actual authorized inputs to replay a different experiment.
The hashes alone cannot recover them. Parity measures reproducibility only.
