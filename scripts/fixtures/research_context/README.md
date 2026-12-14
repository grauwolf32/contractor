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

## Paid reuse of one source

```sh
python3 scripts/research_reuse.py scripts/fixtures/research_context/reuse.jsonl
```

This separate arithmetic control has one selector (50 tokens), one summary
(120) and eight readings (90 per original pair or 50 with the summary).
After three readings the paths tie. The fourth reading saves 40 tokens.
After eight the paths cost 770 and 570. Sharing the note calls with the
reserve comparator gives 1,290 physical tokens. These are synthetic inputs.
See [L03](../../../docs/research/research-cycle-reuse-20261213.md) for measurements.

Each JSON line records a matched case, at most 64 KiB, 64 cases per series.
All rows share a token budget, a fixed reserve and 1–8 ordered goals. The
first source is immutable for a series. A note must match that exact revision
and body digest. The second original is always sent anew. A change of input
starts a new case. Each goal or answer contains two exact source/value keys
and their ordering. Null answers are omissions. The collector verifies
extraction and source identity before encoding keys. The scorer compares
the resulting keys literally and checks that every call is used.

* A physical call has a unique ID, kind, output limit, finish reason and
  observed usage. Only identical selection records may span cases. The
  selector is charged in full on each path. The note paths also pay for
  creation once and every prompt that consumes it.
* Each step has one read, or no call and a terminal reason of selection,
  creation or budget. Keep all unserved goals. Only the rescue arm may add
  one paid restoration to a read, at most once per case. Shared note answers
  must agree. The final answer after an attempted restoration is scored.
* Each prefix reports correct, wrong and absent facts, solved questions,
  losses and gains relative to original pairs, spend by stage, input and
  output, truncations, remaining tokens and the number of cases below the
  reserve. Missing split usage prevents a matched win. The first qualifying
  prefix requires full service, strictly lower cost and both quality targets.
  A null crossing means none qualified within the measured horizon.

## Paragraph expansion

`python3 scripts/research_paragraphs.py scripts/fixtures/research_context/paragraphs.jsonl`
replays three synthetic questions. The first uses one paragraph. The next
needs two. The third has no clear second match and uses the full passage.
The short control exhausts the answer limit twice. All answers and costs
here are fixtures. Measured Qwen4 calls are kept in the local study archive.

Use one normalized case per line, up to 64 lines of 512 KiB. Each source
has a header and up to 32 blank-line-separated paragraphs within 32 KiB.
Each of up to eight questions contains the prompt before and after the
current phrase, zero-based evidence indices and the two source-qualified
values and comparison expected by the scorer. Only the phrase and the first
passage enter retrieval. The second passage is always complete.

The selector is charged once per path. Recorded answer IDs bind the model,
both source revisions, system message, exact prompt and allowed output.
Use only records from the same case. A missing match leaves later costs
and quality unknown. A budget stop counts remaining goals as misses.
Malformed or capped replies consume their measured cost and count as misses.
Only cases with complete receipts support a cost and quality comparison.
