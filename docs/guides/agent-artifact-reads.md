# Review two versions without losing another edit

Start with the [process setup](agent-handoff.md). Use two named inputs for
the same Project address. The [example](../../tests/e2e/agent_artifact_revision_handoff_test.go)
pins the original timetable as `source` and the corrected one as `correction`.
Run admission forks them into distinct local inputs. Pass the assignment name
to `read_input`. When the pinned version is missing, report
`artifact_not_found`. A current read could supply an unrelated answer.

For a split line carry both `nextOffset` and `nextLineOffset`. Stop when the
first is null. The Runtime test reconstructs both UTF-8 payloads, including
a changed last row, after the current binding has moved. Reuse an identical
page already in hand. Two consecutive identical exact windows are permitted,
then the repeat guard rejects another. A new window is a different read.

## Edit a current draft

1. A list gives only an address. Attempting to save an unseen existing draft
   conflicts because a new write is create-only.
2. Read the draft by namespace and name. In the example the first page says
   `14 A`. A second author changes it to `14 C`. A write based on the first
   page conflicts and preserves the other author's version.
3. Compare the next page's `artifact.revision` with the first. Discard both
   pages on change and restart at line one. The example allows one restart.
   Escalate continued churn. Runtime rejects a mixed replacement with
   `tool_input_invalid` until a complete current reread finishes. A sibling
   write in the response that completes the reread must wait another turn.
4. Save the combined `14 C` and `16 B` rows after a successful reread.
   Runtime supplies the precondition. Do not send a revision argument.
   The test counts exactly three stored revisions and checks the accepted
   reference against the independent reader and final Project bytes.

On a lost write response, keep the same bytes and precondition. The existing
file writer's reconciliation test covers a committed write followed by a lost
reply, a conflicting replay and exact readback even if the local file changes.
This is a separate injected transport fault. It does not authorize another
independent write. The process test covers concurrent edits on PostgreSQL.

```sh
go test -count=1 -tags=e2e -timeout 15m ./tests/e2e -run '^(TestAgentArtifactRevisionHandoff|TestRuntimeManagedArtifactWritesAcrossProcesses)$'
(cd runtime && uv run python -m pytest -q -ra -o addopts="" tests/test_named_artifact_reads.py tests/test_tool_repeats.py tests/test_run_artifacts_toolset.py)
```
