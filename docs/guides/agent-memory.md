# Resume from a notebook and check a source

For a short decision, pass the amendment directly as a named input. Add
a notebook when another role must recover an unfinished step. Give the
author and checker distinct material namespaces and the same explicit
`memoryNamespace`. Grant writing to the author and only `read_memory`
to the checker. A Planner can only mirror selected operations for the
eligible `worker_name` values. A passthrough stage does not need a model
for planning. Use [Workflow details](agent-handoff.md) to inspect the
declarations and inspect the pinned Agent to verify tool selection.

The [fixture](../../tests/e2e/testdata/agent-memory/workflow.yaml) uses
`pending` for the instruction to check the correction and `advice` for a
working value. The author freezes only the latter, then replaces it with a
newer observation from the older schedule. The checker reads both notes,
then the assigned source. It returns C even though the current suggestion is
A. Without the amendment it names the missing input. The reviewer has its
own notebook, gets `memory_not_found` there and can still read the selected
snapshot containing B. No physical note address or automatic cross-Run
memory transfer is needed. A new Run starts a new notebook.

## Remember which version supported a note

A Worker with `write_memory` can link a note to one to four successful
document reads in the current invocation. For example, if `read_input`
returned `operationId` 3, a later turn can call

```python
write_memory(name="advice", content="The amendment mentions room B.",
             kind="measurement", source_operations=[3])
```

Choose `assumption`, `measurement` or `reviewed`. Omit both optional fields
for an ordinary note. A later `read_memory` returns the author's logical
name, kind and source states in the supplied order. `matches` describes
the reader's own version. For `changed` or `unavailable`, check the original
before using the claim. An append or ordinary replacement clears attribution
on the new text. Use a new linked write after checking the revised text.
Only the internal note retains exact references and the Stage execution ID.
The snapshot below still requires an independent read of the original.

## Check a note against the original in one Project Run

[checked-memory-facts@1](../../configs/workflows/checked_memory_facts.yaml)
accepts a text or Markdown `source`. The author saves `candidate`. A Server
operation freezes only this note. An omitted candidate stops the Run before
review. A separate Worker reads the snapshot and original. Its only fact
tool, `checked_fact`, requires the selected note name and the operation ID
of a prior read of the assigned original. A read of the note alone fails.
The ordinary `fact` tool in other templates keeps its own contract.

The reviewer decides whether the passage actually supports the statement.
It can publish zero facts and explain why. Inspect the Finding receipt for
the note and original. Inspect the separate Project publication outcome for
`report`. The snapshot stays in the Run. An accepted fact survives a later
failure to publish the report. The [process test](../../tests/e2e/agent_checked_memory_facts_test.go)
uses a scripted reviewer and checks the actual evidence bytes.

## Retrieval cost

With 128 active notes the [Runtime example](../../runtime/tests/test_memory_toolset.py)
measured the following sizes for compact JSON with the fixture clock. Each
row is one tool call. Neither preview includes the body. Search matches
either tag, so even the two-tag search includes an unrelated entry.

| Operation | Returned items | Bytes |
| --- | ---: | ---: |
| List | 128 | 18,747 |
| Search for `pending` or `room` | 3 | 467 |
| Read `pending` | 1 | 203 |

The comparison makes three calls with zero duplicate body reads. When the
name is known, the single targeted read suffices. Recency ranks previews.
A recently edited value can be obsolete. At capacity creation returns
`memory_namespace_full`, replacement of an existing name remains possible.
Read a missing note as a gap. Do not copy a suggestion into the answer just
because the source is missing.

## Reproduce

Use the [disposable setup](agent-handoff.md). The two process cases use
29 scripted turns, including one source read only when assigned. The
separate compacted Worker checks the original exact assignment after its
first committed checkpoint with a changed current binding. Switching the
pinned value from B to C switches the scripted answer. These checks cover
availability and scripted use. Autonomous source selection remains unmeasured.

```sh
go test -count=1 -tags=e2e -timeout 15m ./tests/e2e -run '^(TestAgentMemoryGrounding|TestRepeatMemoryAcrossProcesses|TestMemorySnapshotAcrossProcesses|TestWorkerCompactionContinuesIsolatedWorker)$'
(cd runtime && uv run python -m pytest -qs -o addopts="" tests/test_memory_toolset.py tests/test_worker_compaction.py)
```
