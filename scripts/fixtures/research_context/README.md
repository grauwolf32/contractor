# Closed document replay

From the repository root run

```sh
python3 scripts/research_context.py scripts/fixtures/research_context/{cursor,qualification,accounting}.json
```

The scorer prints one aggregate JSON object per file. It has no network,
model or store access. Run the tests from `runtime` with
`uv run python -m unittest discover -s ../scripts -p 'test_research_context.py'`
to reproduce the fixtures. The tests drive the production overview reader
and its invocation-owned full read against an in-memory table result.
They compare the actual cursor and revision before replacing each transient
cursor with a string of equal encoded length. The reader receives only the
input documents. The scorer loads the labels separately.

## Observations

| Replay | Visible qualifications | Clipped | Excerpt bytes | Additional full read bytes |
| --- | ---: | ---: | ---: | ---: |
| Ordinary view | 1/2 | 1 | 885 | 0 |
| Same selection with exact cursor | 2/2 | 0 | 885 | 1,158 |
| Opt-in overview on the same selection | 2/2 | 0 | 918 | 0 |

The first limitation about the absent date survives. The exact read
shows the second limitation about two rows labelled “Итого”. The paired
`qualification.json` replay restores it for 33 additional serialized bytes in
the overview. Both toolset versions use three Artifact reads in this fixture
(binding, context and result) and the same exact cursor. One check
and one pinned result are sufficient to demonstrate recoverable clipping.
There were no downstream model calls or publications in this replay.
Their outcomes and token costs are unknown. This supports a bounded opt-in
experiment on these documents. It cannot establish a change to the default.

The separate `accounting.json` control reuses that ordinary view, leaves a
second observation unselected and supplies scripted records for arithmetic
only. A correct answer, a wrong answer and a withheld answer give recall
1/3 and precision 1/2. Recorded example calls including compaction sum to
100 and 110 tokens (+10, +10%). These are test values, never measurements
of the table replay or a live Eval.

## Pair format

* Both views inherit one ordered selection of Task IDs, one budget and one
  manifest of frozen local references, handles and digests. Null source means
  unavailable. A missing source key or mismatched label revision gives unknown
  attribution. Distinct goals can share an observation or an exact source.
* A hidden goal names a Task, exact revision, field, literal text and expected
  answer. Use a single distinguishing phrase attested in the labeled document.
  Presence is measured within a field entry. Clipping requires the corresponding
  marker. Only complete exact cursor reads with matching bytes credit a recovery.
* Judgments and publications are scored independently, by goal ID. Null
  denotes confirmed absence. An omitted record is unknown. Recall and precision
  require full publication coverage and a nonempty denominator.
* Each usage record covers all attempted calls in one arm, including retries,
  preparation and compaction. Supply the expected count and at most one record
  per call ID. The total reconciles with the sum of input and output tokens.
  Cached and repeated input are potentially overlapping subsets. Missing
  observations retain partial coverage. A delta requires two complete totals
  and a positive baseline. Byte counts use compact UTF-8 JSON.
* Each file is bounded before parsing. Maximum 32 goals, 32 selected rows,
  64 KiB per overview and 1 MiB of labels, exact reads and other measures
  combined. Invalid pairs fail without quoting the data.
