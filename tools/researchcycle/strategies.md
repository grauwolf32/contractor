# Five ways to choose the next action

[Run the local driver](strategies.py) on a small finite project. Change the
strategy while keeping the same initial facts, source identities, answer
table, scoring and action cap. The driver uses the pinned [decision
policy](policy.py) for ranking and publication. It owns the variable horizon
and the transitions. The existing two-credit graph driver keeps its own
protocol.

## Try it

From the repository root, run the four deterministic selectors and replay
one sequence of commands for the model-directed control.

```sh
lab=tools/researchcycle
world="$lab/testdata/four_rules.json"
for strategy in explore_verify discrimination falsification adaptive
do
  python3 -B "$lab/strategies.py" "$strategy" "$world" --budget 4
done
printf 'observe b\nexpand\nreread memo\nstop\n' |
  python3 -B "$lab/strategies.py" naive "$world" --budget 4
```

The last JSON line holds the complete report. Each event contains the
visible state before selection, action, reason, cost and any reply received.
The report records the selected rule or abstention, spent and remaining
credits. Invalid input exits with code 2 and no final report.

The [fixture](testdata/four_rules.json) has a wrong summary of `memo`. The
raw readings follow C. With four credits these are the first divergent
decisions. They are regression examples, with no inference about which
strategy generalizes.

| Selector | Paid actions on the fixture | Decision rule |
| --- | --- | --- |
| `naive` | b, expand, reread memo | An external model chooses each legal command, including an early stop. The example uses a recorded command stream. |
| `explore_verify` | expand, a, b, c | Open all four rules, then prefer the first question separating the current two leaders. If none does, use the first informative question. |
| `discrimination` | expand, b, a, c | Maximize the number of separated pairs among rules scoring at least as well as the runner-up. Break ties by the number separated in the full pool. |
| `falsification` | expand, c, a, b | Find a single outcome contradicting the leader and supporting the most rivals. Break ties by how many rivals predict any different outcome. |
| `adaptive` | a, b, expand, reread memo | Recompute after each action. Check disputed memory, consider expanding a stalled pool, then challenge a unique leader or discriminate among contenders. |

On the example, `a` separates A and B. The three outcomes of `b` separate
five of the six pairs. For `c` one possible reply contradicts A and supports
all three alternatives. These distinct objectives can select different
questions even with identical predictions and no access to the true rule.

## Supplying a model

With `naive`, stdout also emits a single visible JSON prompt per choice.
Return exactly one listed command on each line of stdin. A Python caller can
instead call `simulate(world, "naive", budget=4, model=choose)` with
`tools/researchcycle` on `PYTHONPATH`. The callback receives the same prompt
as text and returns a command string. The model never needs the world file.
Only pass the visible prompt to the model. The lab runs locally, with no
credential handling, network calls or automatic retries. A missing reply
fails the attempt. The caller owns model timeouts and token accounting.

## World and budget

- `predictions` maps an origin to four nonnegative integer predictions
  ordered A through D. `answers` gives the original value at each origin.
  The two maps have the same keys. Keep evaluation labels outside the world.
  No original or hidden candidate column appears in the prompt before it
  has been purchased.
- `memory` holds up to four initial `origin` and `value` records. Matching
  duplicate origins count once. Contradictory copies are invalid. Distinct
  origins assert independent measurements, including repeated measurements
  of the same input. Specify at most sixteen additional origins.
- The budget is 0–6 credits, default 3. `observe X` adds one fresh source,
  `reread X` replaces a memory by the original exactly once, and `expand`
  retains A and B and opens C and D. Each costs one credit. Expansion is
  available once with at least two credits and a fresh source remaining.
  The first three deterministic selectors take it as soon as possible.
- Adaptive rereads a memory contradicted by a top-scoring rule when even
  the best rule has a disagreement. Otherwise it expands if no question
  separates any visible pair, or if a raw reading has been acquired and the
  lead is tied or imperfect. It then uses the same falsification or
  discrimination criteria. All selectors recalculate scores on the entire
  retained history after a pool change.
- Each disagreement costs one point. Fewer is better. Source and rule IDs
  break selection ties in ascending order. `stop` is free. A final tie
  yields no prediction. Static selection stops if no remaining question
  separates a pair, after checking the expansion rule. No paid actions
  remain at budget exhaustion.

The action cap measures opportunity cost only. For a live comparison, freeze
the task and strategy versions, record real model costs independently and
compare identical held-out assignments. Test the adaptive triggers against
an equally frequent signal-free control before attributing gains to timing.
No production default or historical Eval depends on these examples.

## Replaying a live choice

[turn.py](turn.py) connects a single offline Python workspace to the model's
tool loop for G08–G11 (`.local/docs/research/glm-five-selectors-20261214.md`).
It does not contact a gateway. In the interactive control, the Worker starts
with `python3 -B turn.py naive`. The program returns a turn number and
the exact visible JSON from the callback. The Worker submits the number
and one action. A run with the test fixture might proceed like this:

```sh
lab="$PWD/tools/researchcycle"
tmp=$(mktemp -d)
cp "$lab/testdata/four_rules.json" "$tmp/world.json"
(
  cd "$tmp" || exit 1
  python3 -B "$lab/turn.py" naive
  python3 -B "$lab/turn.py" naive 1 expand
  python3 -B "$lab/turn.py" naive 2 observe b
  python3 -B "$lab/turn.py" naive 3 reread memo
  python3 -B "$lab/turn.py" naive 4 observe a
  test -s report.json
)
```

A fresh workspace for a deterministic arm needs just one invocation, for
example `python3 -B turn.py discrimination`. In live runs the model invokes
the driver and publishes the completed file in every arm. Only `naive` pays
for interactive decisions. Count the complete model usage and report
selection calls separately. A call following a returned TURN is attributed
to selection. Include input tokens, output tokens and any repeats.

Each allocation has one writer. The driver reconstructs up to four actions
from numbered files. Retrying the same number and choice returns the same
visible state. Changing a recorded choice, skipping a number or adding a
choice after stop fails. A terminal retry can recreate a missing report
after the last choice was persisted. The receipt binds code, world, mode
and budget. Replay also compares every event, observed tool output and
published bytes after canonical JSON serialization.

In this lab only the commands above and publication are allowed. The answer
table is a workspace file, so trace inspection is essential. Any unexpected
file reads or commands invalidate that assignment. The true rule and hidden
test examples are never in the archive. Run the tests from the repository
root with `python3 -B -m unittest discover -s tools/researchcycle -p 'test_*.py'`.
